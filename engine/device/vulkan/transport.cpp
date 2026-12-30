// SPDX-License-Identifier: MIT
#include "../passes/rays.hpp"
#include "../passes/deform.hpp"
#include "transport-passes.hpp"
#include "device-watch.hpp"
#include "raster-switch.hpp"
#include <type_traits>
#include "ray-shadow-pass.hpp"
#include "ray-transport.hpp"
#include "capture.hpp"
#include "clusters.hpp"
#include "pages.hpp"
#include "visibility.hpp"
#include "thin.hpp"
#include "lobes.hpp"
#include "field.hpp"
#include "open-sky.hpp"
#include "../../materials/sky.hpp"
#include "../../render/atmosphere.hpp"
#include "../../materials/environment.hpp"
#include "../lost-device.hpp"
#include "../diffuse-cache.hpp"
#include "../fog.hpp"
#include <cstdio>

namespace engine::gpu {
namespace {
// Validate the public contract before creating any resources. Do not silently drop
// an effect that would change the picture. Geometry and visibility have their
// existing, observable fallback paths in Pipeline.
void checkVulkan(const render::Scene& scene, const Quality& q) {
#ifndef ENGINE_MATERIAL_MAPS
    if (q.materialMaps)
        throw std::invalid_argument("Build with ENGINE_MATERIAL_MAPS to enable map replacement");
#endif
    render::checkPoser(scene, q.skinning);
    detail::checkSkinSource(scene, q.skinning, q.computeBend);
    detail::checkShaders(scene, q.shaders.size());
}

bool tracePrograms(const Quality& q, const std::filesystem::path& directory) {
    if (q.tracing == Tracing::raster)
        return false;
    const std::string prefix = q.atmosphere ? "atmosphere-" : q.photometric ? "physical-" : "";
    const auto camera = prefix + (q.differentialMotion ? "motion-ray-ps.spv" : "ray-ps.spv");
    if (std::filesystem::exists(directory / camera) &&
        (!q.sampleCutouts || std::filesystem::exists(directory / (prefix + "coverage-ray-ps.spv"))))
        return true;
    return passes::rays::transport(q.tracing, "Required Vulkan ray transport shaders are missing. Call "
                                              "engine_stage_ray_transport for the target");
}

std::vector<uint8_t> hudModes(const vk::TextureSet& textures) {
    std::vector<uint8_t> modes;
    modes.reserve(textures.formats.size());
    for (const auto format : textures.formats)
        modes.push_back(detail::hudMode(format));
    return modes;
}
} // namespace

struct Pipeline::Impl {
    vk::Context context;
    render::Scene& scene;
    Config config;
    Quality quality;
    vk::ThinGeometry thin;
    std::string cullingFallback, clusterFallback;
    std::unique_ptr<vk::ClusterPass> picks;
    std::vector<uint8_t> moving;
    // The host may release its environment at constructor return. Keep the two
    // atlases available to build another raster profile or a replacement scene.
    std::optional<materials::Environment> environment, probe;
    std::optional<materials::SkyPicture> sky;
    std::optional<render::atmosphere::Atlas> atmosphere;
    std::unique_ptr<vk::Geometry> geometry;
    std::unique_ptr<vk::RayTransport> trace;
    std::unique_ptr<vk::Pages> pages;
    std::unique_ptr<vk::HostResolve> extension;
    std::unique_ptr<vk::TransportPasses> passes;
    std::vector<uint8_t> modes;
    Hud hud;
    std::uint64_t lastPicture = 0;
    bool beside = false;
    vk::DeviceWatch<vk::Context> watch{context};
    DeviceLimits limits;
    Output request;
    OutputState display{.format = "Vulkan RGBA8 SDR"};
    struct Refusal {
        upscaling::Extent output;
        unsigned edits = 0;
        UpscaleReason reason = UpscaleReason::none;
        std::string detail;
    };
    vk::RasterSwitch raster;
    Refusal mainRefusal;
    std::vector<Refusal> targetRefusals;
    UpscaleFormatTier tier = UpscaleFormatTier::none;
    upscaling::Limits compute;

    // A failed present may already have overwritten the window image.
    // An abandoned recording or another camera leaves its serial alone.
    [[nodiscard]] bool hasPicture() const noexcept {
        return lastPicture && lastPicture == passes->displaySerial();
    }

    // Evaluate only at a frame boundary. Keep the existing render targets and
    // histories live if either WSI negotiation or display allocation fails.
    void evaluate(const Output& next) {
        context.wait();
        auto chosen = context.evaluate(next);
        try {
            passes->configureOutput(chosen);
        } catch (const DeviceLost&) {
            throw; // Trying to restore a stopped device could mask the original failure.
        } catch (...) {
            auto restore = request;
            restore.hdr = display.hdr ? Hdr::always : Hdr::off;
            (void)context.evaluate(restore);
            throw;
        }
        if (display.hdr != chosen.hdr)
            lastPicture = 0;
        display = std::move(chosen);
        request = next;
        context.outputCheck.applied();
    }
    void followDisplay(bool window = true) {
        if (context.outputCheck.due(request.hdr, window))
            evaluate(request);
    }

    Impl(render::Scene& source, const Config& cfg, const Quality& options)
        : context(cfg, options.rayShadows || options.tracing != Tracing::raster), scene(source), config(cfg),
          quality(options), thin(context, scene, quality) {
        config.vulkanSurface = nullptr;
        if (quality.upscale) {
            tier = vk::Fsr31::supported(context);
            compute = vk::Fsr31::limits(context);
        }
        if (const auto* reason = detail::cullingObstacle(quality, scene, config.shaderDirectory))
            cullingFallback = reason;
        else if (quality.differentialMotion)
            cullingFallback = "Quality::differentialMotion";
        quality.occlusionCulling = cullingFallback.empty();
        moving = detail::movingShaders(config.shaderDirectory, quality);
        if (quality.virtualGeometry) {
            if (const auto* reason =
                    vk::ClusterPass::obstacle(context, quality, scene, config.shaderDirectory)) {
                clusterFallback = reason;
                quality.virtualGeometry = 0;
            } else {
                picks = std::make_unique<vk::ClusterPass>(context, config, quality);
            }
        }
        if (quality.environment)
            quality.environment = &environment.emplace(*quality.environment);
        if (quality.probeEnvironment)
            quality.probeEnvironment = &probe.emplace(*quality.probeEnvironment);
        if (quality.sky)
            quality.sky = &sky.emplace(*quality.sky);
        if (quality.atmosphere)
            quality.atmosphere = &atmosphere.emplace(*quality.atmosphere);
        VkPhysicalDeviceMaintenance3Properties max{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
        VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &max};
        vkGetPhysicalDeviceProperties2(context.physical, &props);
        limits = {max.maxMemoryAllocationSize, context.properties.limits.maxStorageBufferRange,
                  context.properties.limits.maxImageDimension2D};
        if (quality.lobes) {
            // Reserve all three defaults before the geometry uploads its texture set.
            (void)render::bindMaterials(scene);
            (void)render::bindLobeMaps(scene);
        }
        geometry = std::make_unique<vk::Geometry>(context, scene, config, &quality);
        if (tracePrograms(quality, config.shaderDirectory))
            trace = vk::RayTransport::create(context, *geometry, quality);
        detail::resolveShadowFallback(quality, bool(trace));
        if (quality.lobes) {
            geometry->lobes = std::make_shared<vk::LobeMaps>(context, scene, geometry->textures, config);
            geometry->rememberLobes(scene);
        }
        if (!quality.hostPictures.empty())
            geometry->pictures = std::make_shared<vk::Pictures>(context, quality.hostPictures);
        if (std::ranges::find(quality.shaders, terrainLayersShader) != quality.shaders.end())
            geometry->terrain = std::make_shared<vk::TerrainLayers>(context, geometry->pictures.get());
        if (quality.resolve || quality.field.enabled()) {
            extension = std::make_unique<vk::HostResolve>(context, config, quality);
            quality.resolve = nullptr;
        }
        modes = hudModes(geometry->textures);
        if (quality.shadowPages)
            pages = std::make_unique<vk::Pages>(context, config, quality, *geometry);
        passes = std::make_unique<vk::TransportPasses>(context, config, quality, *geometry, thin, pages.get(),
                                                       trace.get());
    }

    ~Impl() {
        try {
            context.wait();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
        }
    }
};

Pipeline::Pipeline(render::Scene& scene, const Config& config, Quality quality)
    : upscaleRequestedSamples(quality.sceneSamples),
      upscalePreparedOffRaster(detail::startRaster(detail::prepareQuality(quality, scene.thin.empty()))),
      impl_([&] {
          checkVulkan(scene, quality);
          // Later Pipeline::edit calls validate only the listed vertex ranges.
          detail::checkBaked(scene, quality.bakedLight);
          detail::checkPicturesRead(config.shaderDirectory, quality);
#ifdef ENGINE_STUDIO_BENCHMARK
          if (quality.benchmark && !config.trackMemory) {
              auto tracked = config;
              tracked.trackMemory = true;
              return std::make_unique<Impl>(scene, tracked, quality);
          }
#endif
          return std::make_unique<Impl>(scene, config, quality);
      }()),
      renderer(scene), width(config.width), height(config.height),
      bendSize(quality.computeBend ? impl_->geometry->skin.bindPose().size() : 0),
      photometric(quality.photometric) {
    outputPass = quality.outputPass;
    bloomPyramid = quality.bloomPyramid;
    focusReserved = quality.focusBlur;
    outlineSamples = quality.outlineSamples;
    patchesReserved = quality.indirectSurfaces;
    screenReflections = quality.screenReflections;
    if (quality.diffuseGrid) {
        const auto scratch = std::max(detail::pointLayout(width, height).bytes(),
                                      detail::probeSnapshotBytes(fieldCount * fieldLevels));
        if (diffuseEnd(quality.diffuseDraws) + scratch > std::min(limits().buffer, limits().storage))
            quality.diffuseDraws = std::min(quality.diffuseDraws, Quality{}.diffuseDraws);
        if (quality.environment)
            distantLight = detail::environmentLobes(*quality.environment);
    }
    solidWidths = impl_->thin.draws.solidFallback;
    radialWidths = impl_->thin.draws.radialCoverage;
    stripWidths = impl_->thin.enabled;
    lobedHosts = detail::lobedShaders(config.shaderDirectory, quality);
    // The device and the public frame planner must use the same fallback.
    detail::resolveShadowFallback(quality, tracing());
    initShadows(scene, quality);
    if (tracing())
        renderer.output().masks.resize(scene.draws.size());
    // Profile replacements outlive the caller's span.
    impl_->quality.reflectionPlanes = planes;
    geometryAsked = quality.virtualGeometry != 0;
    geometryReason = impl_->clusterFallback;
    if (impl_->picks)
        clusterStore = &impl_->picks->store;
    renderer.output().motion.configure(impl_->moving, scene.draws.size());
    cullingAsked = impl_->passes->visibility() != nullptr;
    cullingReason = impl_->cullingFallback;
    initializeUpscale(quality, !detail::seeingShaders(config.shaderDirectory, quality).empty());
}
Pipeline::~Pipeline() = default;
std::string Pipeline::adapter() const {
    return impl_->context.properties.deviceName;
}
std::optional<LostDevice> Pipeline::lost() const {
    return impl_->watch.report();
}
void Pipeline::loseDevice() {
    impl_->watch.simulate();
}
DeviceLimits Pipeline::limits() const noexcept {
    return impl_->limits;
}
bool Pipeline::directSkinning() const noexcept {
    const auto& skin = impl_->geometry->deformation;
    return skin && skin->direct();
}
TextureStats Pipeline::textureStats() const {
    return impl_->geometry->textures.stats;
}
std::optional<std::uint64_t> Pipeline::localMemoryHeadroom() const noexcept {
    return impl_->watch.stopped() ? std::nullopt : impl_->context.headroom();
}
render::MemoryReport Pipeline::memory() const {
    render::MemoryReport report;
    if (const auto& book = impl_->context.memory)
        book->write(report);
    return report;
}
double Pipeline::graphicsBytes() const {
    return double(memory().bytes);
}
bool Pipeline::coatMapsLimited() const noexcept {
    const auto& maps = impl_->geometry->lobes;
    return maps && maps->coatMapsLimited;
}
unsigned Pipeline::compiling() const noexcept {
    return 0;
}
ProgramState Pipeline::programState() const {
    return {};
}
bool Pipeline::tracing() const {
    return bool(impl_->trace);
}
bool Pipeline::raysReady() const {
    return impl_->passes->raysReady();
}
bool Pipeline::cloudsArrive(unsigned target) const {
    const auto* sky = impl_->passes->sky();
    return sky && sky->arrives(target == UINT32_MAX ? 0 : target + 1);
}
void Pipeline::finishVendorFrame() noexcept {}

void Pipeline::resize(unsigned w, unsigned h) try {
    if (!w || !h || w > limits().texture || h > limits().texture)
        throw std::invalid_argument("Invalid Vulkan drawable size");
    impl_->watch.require();
    if (hdrRequested)
        impl_->evaluate(impl_->request);
    if (w == width && h == height)
        return;
    impl_->passes->resize({w, h});
    width = impl_->config.width = w;
    height = impl_->config.height = h;
    impl_->lastPicture = 0;
    reset();
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}

bool Pipeline::switchRaster() try {
    impl_->watch.require();
    impl_->context.wait();
    impl_->geometry->flush();
    return impl_->raster.attempt(direct.upscale.get(), {width, height}, [&] {
        auto q = impl_->quality;
        q.shadowResolution = spareRaster->shadowResolution;
        q.sceneSamples = spareRaster->sceneSamples;
        q.alternateRaster = activeRaster;
        auto next = std::make_unique<vk::TransportPasses>(impl_->context, impl_->config, q, *impl_->geometry,
                                                          impl_->thin, impl_->pages.get());
        next->configureOutput(impl_->display);
        next->configureViews(activeViews);
        if (!targets.empty())
            next->setTargets(targets, *impl_->geometry);
        next->retainLights(*impl_->passes);
        static_assert(std::is_nothrow_move_assignable_v<Quality>);
        impl_->passes = std::move(next);
        impl_->quality = std::move(q);
        impl_->lastPicture = 0;
    });
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}
SceneStorage Pipeline::store(const render::SceneEdit& edit) try {
    if (!editable())
        throw std::logic_error("Scene edits need raster rendering without compute bends or map replacement");
    impl_->watch.require();
    checkVulkan(impl_->scene, impl_->quality);
    vk::SceneUpdate update(impl_->context, *impl_->geometry, impl_->scene, edit, impl_->quality,
                           impl_->config);
    const auto summary = update.summary();
    std::vector<uint8_t> modes;
    if (summary.texturesChanged)
        modes = hudModes(update.textures());
    impl_->passes->edit(*impl_->geometry, summary, [&](bool waited) { update.commit(waited); });
    if (summary.instancesGrew && impl_->pages)
        impl_->pages->rebind(*impl_->geometry);
    if (summary.texturesChanged)
        impl_->modes = std::move(modes);
    return update.storage;
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}
void Pipeline::setMaterialMaps(std::span<const MaterialMap> maps) try {
    prepareMaps(maps);
    impl_->watch.require();
    auto& g = *impl_->geometry;
    impl_->context.wait();
    g.flush();
    if (maps.empty())
        g.edited = {};
    else {
        const detail::MapSet plan(g.maps.size(), maps);
        g.edited = g.bind(impl_->context, &plan, impl_->config);
    }
    g.useEdited = true;
    commitMaps(maps);
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}
bool Pipeline::selectResidentMaps(bool enabled) {
    auto& g = *impl_->geometry;
    if (g.edited.sets.empty())
        return false;
    g.useEdited = enabled;
    return true;
}

void Pipeline::storeHud(const Hud& hud, std::span<const uint8_t> declared) {
    detail::checkHud(hud.quads(), impl_->modes, declared, impl_->geometry->textures.formats);
    impl_->hud = hud;
}
void Pipeline::configureTargets(std::span<const RenderTarget> list) try {
    impl_->watch.require();
    std::vector<Impl::Refusal> fresh(upscaleInitial ? list.size() : 0);
    impl_->passes->setTargets(list, *impl_->geometry);
    impl_->targetRefusals.swap(fresh);
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}
void Pipeline::presentTargets(const Hud& hud, glm::vec4 clear) try {
    validateLighting({.clear = clear});
    impl_->watch.require();
    impl_->context.wait();
    impl_->followDisplay();
    impl_->passes->present(hud, clear, *impl_->geometry);
    impl_->beside = false;
    impl_->lastPicture = impl_->passes->displaySerial();
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}
std::uint64_t Pipeline::targetStorage(unsigned i) const noexcept {
    if (i >= targets.size())
        return 0;
    return uint64_t(targets[i].width) * targets[i].height * (20u * activeRaster.sceneSamples + 16u + 4u) +
           impl_->passes->extraTargetBytes(i) + impl_->passes->upscaleBytes(i + 1);
}
void Pipeline::chargeViewStorage(RasterStorage& storage) const noexcept {
    impl_->passes->chargeViewStorage(storage);
    if (upscaleInitial) {
        storage.histories += impl_->passes->upscaleBytes(0);
        for (unsigned i = 0; i < targets.size(); ++i)
            storage.targets += impl_->passes->upscaleBytes(i + 1);
    }
}
void Pipeline::reportTemporal(TemporalState& state) const noexcept {
    impl_->passes->reportTemporal(state);
}
void Pipeline::configureViews(const ViewProfile& profile) {
    impl_->watch.run([&] { impl_->passes->configureViews(profile); });
}
bool Pipeline::prepareDetail(unsigned target) {
    return impl_->watch.run([&] { return impl_->passes->prepareDetail(target); });
}
bool Pipeline::mirrorAvailable(unsigned target) const noexcept {
    return impl_->passes->mirrorAvailable(target);
}
void Pipeline::applyOutput(const Output& o) {
    impl_->watch.run([&] { impl_->evaluate(o); });
}
OutputState Pipeline::outputState() const {
    return impl_->display;
}
void Pipeline::requireHistory() const {
    impl_->watch.require();
}
std::optional<ExposureReading> Pipeline::reading(unsigned slot) const {
    return impl_->watch.run([&] { return impl_->passes->reading(slot); });
}

bool Pipeline::submit(const Packet& packet, const Lighting& light, const Effects& effects,
                      FrameStats::Totals* stats) try {
    impl_->watch.require();
    if (impl_->extension)
        impl_->extension->preflight(packet.field);
    auto& g = *impl_->geometry;
    const bool directView = packet.target == UINT32_MAX;
    impl_->followDisplay(directView);
    const auto slot = directView ? 0u : packet.target + 1;
    if (packet.hidden.active()) {
        // Decide from the actual raster extent. A smaller temporal view can
        // still fit on a device which cannot hold the full output pyramid.
        const pyramid::Pyramid pyramid({packet.temporal.width, packet.temporal.height});
        if (4ull * pyramid.texels > std::min(limits().storage, limits().buffer)) {
            auto& view = cullingViews.at(slot);
            view.reason = "The depth pyramid exceeds the Vulkan buffer limit";
            view.tested = false;
            packet.hidden.begin(0);
        }
    }
    auto* picks = packet.store && packet.picked.active() ? impl_->picks.get() : nullptr;
    const vk::UpscaleFrame scale{packet.upscaleDetailBias, packet.upscalePhaseCount, packet.clipPlanes};
    const bool enlarged =
        packet.upscalePrepared &&
        (packet.upscale.active == UpscaleActive::fsr31 ||
         (packet.upscale.active == UpscaleActive::single && packet.upscale.render != packet.upscale.output));
    const passes::deform::View pose(bool(batch), !directView, packet.view.reset, impl_->beside);
    const bool hasExtension =
        impl_->extension && (!packet.field.inputs.empty() || packet.field.copy.tag || effects.resolve.enabled);
    const auto flightPlan = impl_->passes->beginFlight(
        g, {.view = slot,
            .directView = directView,
            .shareDeform = pose.share,
            .computeBend = impl_->quality.computeBend,
            .hasHud = directView && !impl_->hud.empty(),
            .hasTrace = impl_->trace != nullptr,
            .hasPicks = picks != nullptr,
            .hasFeed = packet.feed != nullptr,
            .enlarged = enlarged,
            .hasDrops = packet.weather.drops.count != 0,
            .hasShelter = packet.weather.shelter != nullptr,
            .hasDebug = packet.debug.active(),
            .hasOutline = packet.outline.active(),
            .hasExtension = hasExtension,
            .hasLastPass = directView && effects.lastPass != nullptr,
            .openSkyEnabled = effects.openSky.enabled(),
            .rayShadowsEnabled = effects.rayShadows.enabled});
    auto exposed = light;
    exposed.exposure = impl_->passes->beginExposure(slot, light.exposure, packet.hostCut, effects);
    auto frame =
        detail::constants(packet, exposed, effects, activeRaster.shadowResolution, g.skin.firstDraw());
    frame.temporal.x = std::min(frame.temporal.x, packet.memory);
    frame.scene.x = float(activeRaster.sceneSamples);
    frame.direction.w = float(packet.shadeOffset);
    // Supplied rectangles follow the local light records, in words.
    if (packet.patchOffset)
        frame.bounce.w = -float(packet.patchOffset);
    if (photometric) {
        detail::configurePhotometry(frame, effects,
                                    impl_->quality.environment != nullptr ||
                                        (impl_->quality.openSky && effects.openSky.enabled()),
                                    packet.hasLocalLights(), packet.reconstructSpots, false);
        if (packet.plainSpots)
            frame.reserved[0].x = 2;
        frame.radiance.w = detail::layerWord(light, packet.layeredLamps);
    }
    if (reversedDepth)
        detail::reverseDepth(frame, packet.clipPlanes);
    impl_->passes->configureTemporal(frame, slot, packet.temporal, packet.unchangedSurfaces,
                                     packet.accumulate, packet.resetDetail, packet.recoverEdges);
    if (!flightPlan.stagePending)
        g.flush();
    if (g.deformation)
        g.deformation->prepare(impl_->context, g.skin, packet.bend, packet.pose, effects,
                               pose.reset, pose.share, !directView, g.vertices);
    if (impl_->trace)
        impl_->trace->prepare(g, packet.instances, packet.masks);
    if (impl_->pages)
        impl_->pages->prepare(packet.shadowWords, packet.changes, flightPlan.flight);
    if (picks) {
        const auto plain =
            packet.picked.plain(packet.ranges.empty() ? g.draws : packet.ranges, packet.opaque);
        picks->prepare(slot, packet.picked, g, frame.vp, plain, activeRaster.sceneSamples, reversedDepth,
                       packet.view.reset, !impl_->quality.screenReflections);
    } else if (packet.feed) {
        impl_->picks->feed();
    }
    impl_->passes->render(
        packet, frame, exposed, effects, g, {packet.casters, packet.rayLevels, packet.choices},
        directView ? &impl_->hud : nullptr, packet.lightWords, slot, stats, packet.effectCut,
        packet.shadowWords, packet.debug, packet.outline,
        vk::DiffuseWork{packet,
                        impl_->quality.diffuseGrid ? diffuseEnd(diffuseMost) : render::lights::MAX_BYTES},
        packet.camera, packet.captureFront(), packet.panes, &packet.hidden, packet.mirror, packet.mirrorDraws,
        vk::VolumeWork{packet.volumes, packet.lamps, &impl_->scene}, impl_->extension.get(),
        packet.field, packet.weather, picks, enlarged ? &scale : nullptr, &packet.temporal, flightPlan);
    if (flightPlan.stagePending) {
        g.pending.clear();
        g.pendingBytes = 0;
    }
    if (packet.volumes && !packet.volumes->empty())
        volumeLayer = impl_->passes->volumeLayer();
    const auto* sky = impl_->passes->sky();
    const bool opened = activeSky.asked != render::SkyTier::off && sky;
    activeSky.bytes = sky ? sky->memory() : 0;
    activeSky.lightAge = sky ? float(sky->age()) : 0.f;
    activeSky.cloudsComing = opened && sky->waits();
    cloudsShown = opened && sky->cloudy() ? 60 : cloudsShown - (cloudsShown > 0);
    activeWeather.bytes = impl_->passes->weatherBytes();
    volumeStorage = impl_->passes->volumeBytes();
    g.skin.committed();
    activeDiffuse = !packet.diffuseOffset ? DiffuseTechnique::off
                    : packet.diffuseField ? DiffuseTechnique::probes
                                          : DiffuseTechnique::surface;
    activeScatter = impl_->passes->scatterMode();
    activePoints = impl_->passes->points();
    activeDiffuseBytes = packet.diffuseOffset && packet.diffuseField && !packet.diffuseReuse
                             ? detail::probeSnapshotBytes(packet.diffuseCells)
                             : 0;
    activeDiffuseBytes = std::max(activeDiffuseBytes, impl_->passes->pointBytes());
    activeContact = impl_->passes->contactShadows();
    activeContactLamps = impl_->passes->contactLamps();
    if (g.deformation)
        g.deformation->committed();
    impl_->beside = impl_->beside || directView;
    activeLayer = PictureLayer(effects.finish.debug);
    if (directView)
        impl_->lastPicture = impl_->passes->displaySerial();
    activeRays = impl_->passes->rayShadows();
    if (effects.rayShadows.enabled && !impl_->quality.rayShadows)
        activeRays.reason = "Quality::rayShadows is off";
    return true;
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}

#ifdef ENGINE_STUDIO_BENCHMARK
void Pipeline::benchmarkWait() const {
    impl_->watch.run([&] {
        if (!impl_->hasPicture())
            throw std::logic_error("Render a Vulkan studio frame before waiting for a benchmark result");
        impl_->context.wait();
    });
}

BenchmarkSample Pipeline::benchmarkSample() const {
    benchmarkWait();
    return impl_->watch.run([&] {
        auto result = impl_->passes->benchmarkSample();
        result.videoBytes = memory().bytes;
        return result;
    });
}
#endif

void Pipeline::capture(const std::filesystem::path& path) const {
    impl_->watch.run([&] {
        if (!impl_->hasPicture())
            throw std::logic_error("Draw a frame before Vulkan capture");
        vk::capture(impl_->context, impl_->passes->display(), path, impl_->display.paperWhite);
    });
}

const char* Pipeline::geometryWaits(unsigned slot, glm::uvec2 pixels, std::uint64_t detail,
                                    std::size_t objects, bool) {
    return impl_->watch.run(
        [&] { return impl_->picks->reserve(slot, pixels, detail, objects, geometryStale); });
}
bool Pipeline::geometryBegun() const {
    return true;
}
const clusters::Room& Pipeline::geometryRoom() const {
    return impl_->picks->room();
}
unsigned Pipeline::geometryHolds(std::size_t objects, unsigned share) {
    return impl_->picks->holds(objects, share);
}
std::uint64_t Pipeline::geometryBytes() const {
    return impl_->picks->bytes();
}
const clusters::Counts& Pipeline::geometryCounts(unsigned slot) const {
    return impl_->watch.run([&]() -> const clusters::Counts& { return impl_->picks->counts(slot); });
}
std::span<const clusters::Counts> Pipeline::geometryFinished(unsigned) const {
    return impl_->picks->finished();
}
const char* Pipeline::cullingWaits(unsigned) {
    return impl_->passes->visibility() ? nullptr : impl_->cullingFallback.c_str();
}
std::span<const unsigned> Pipeline::cullingCounts(unsigned slot) const {
    return impl_->watch.run([&]() -> std::span<const unsigned> {
        static constexpr std::array<unsigned, hidden::COUNTS> empty{};
        if (auto* visibility = impl_->passes->visibility())
            return visibility->counts(slot);
        return empty;
    });
}
std::uint64_t Pipeline::cullingBytes() const {
    if (const auto* visibility = impl_->passes->visibility())
        return visibility->bytes();
    return 0;
}
bool Pipeline::resizePages(unsigned count, unsigned size, bool optional) try {
    impl_->watch.require();
    impl_->context.wait();
    impl_->geometry->flush();
    auto q = impl_->quality;
    q.shadowPages = count;
    q.pageSize = size;
    try {
        auto pool = std::make_unique<vk::Pages>(impl_->context, impl_->config, q, *impl_->geometry);
        // The layout is independent of page dimensions. Only retire the old
        // pool after all of its readers have been rebound. In particular keep
        // feed colours, live volumes and exposure state across this change.
        impl_->passes->replacePages(*pool);
        impl_->pages = std::move(pool);
        impl_->quality.shadowPages = count;
        impl_->quality.pageSize = size;
        return true;
    } catch (const DeviceLost&) {
        throw;
    } catch (const std::runtime_error&) {
        if (optional)
            return false;
        throw;
    }
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}
bool Pipeline::pollField(uint64_t tag, std::span<glm::vec4> destination) {
    return impl_->watch.run([&] {
        if (!impl_->extension)
            throw std::invalid_argument("No field was reserved on the Vulkan pipeline");
        return impl_->extension->poll(tag, destination);
    });
}
std::uint64_t Pipeline::layTerrain(unsigned material, unsigned slot, const detail::TerrainPack& pack) {
    return impl_->watch.run([&] { return impl_->geometry->terrain->place(material, slot, pack); });
}
std::uint64_t Pipeline::paintTerrain(unsigned slot, uint32_t x, uint32_t y, uint32_t widthInCells,
                                     uint32_t heightInCells, std::span<const uint8_t> pixels) {
    return impl_->watch.run(
        [&] { return impl_->geometry->terrain->paint(slot, x, y, widthInCells, heightInCells, pixels); });
}
void Pipeline::paintPicture(unsigned id, const PictureRect& r, std::span<const uint8_t> pixels,
                            unsigned stride) {
    impl_->watch.run([&] { impl_->geometry->pictures->paint(id, r, pixels, stride); });
}
upscaling::Choice Pipeline::prepareUpscale(unsigned target, upscaling::PlanInput input,
                                           UpscaleState& state) try {
    auto& p = *impl_;
    p.watch.require();
    const unsigned slot = target == UINT32_MAX ? 0u : target + 1;
    auto& refusal = slot ? p.targetRefusals.at(target) : p.mainRefusal;
    const auto edits = (slot ? views[target]->history.upscale : direct.upscale)->edits;
    if (refusal.output != input.output || refusal.edits != edits)
        refusal = {input.output, edits};
    input.refused[2] = refusal.reason;
    input.limits = p.compute;
    input.tier = p.passes->supportsUpscale() ? p.tier : UpscaleFormatTier::none;
    const auto& q = p.quality;
    const bool nativeOnly =
        !q.photometric || activeRaster.sceneSamples != 1 || p.trace || q.sampleCutouts || p.extension;
    if (nativeOnly) {
        input.allowSuperResolution = false;
        input.requiresNativeSize = true;
        if (!input.combinationDetail)
            input.combinationDetail =
                "This Vulkan camera needs native-size colour or depth. Use a single-sample photometric "
                "raster camera without full ray tracing, masked samples or a custom resolve.";
    }
    auto& support = state.support;
    for (auto* vendor : {&support.dlss, &support.fsrRuntime}) {
        vendor->provider = vendor == &support.dlss ? UpscaleActive::dlss : UpscaleActive::fsr31Runtime;
        vendor->reason = UpscaleReason::backendUnavailable;
        for (auto& mode : vendor->modes)
            mode.reason = vendor->reason;
    }
    support.fsr =
        upscaling::portableSupport(input.output, input.tier, input.limits, true, input.compositeSnapshot);
    auto& temporal = support.temporal;
    temporal.provider = UpscaleActive::temporal;
    temporal.available = reconstruction && p.context.features.fragmentStoresAndAtomics;
    temporal.reason = temporal.available ? UpscaleReason::none : UpscaleReason::historyUnavailable;
    for (unsigned i = 0; i < temporal.modes.size(); ++i) {
        const auto size = upscaling::renderSize(input.output, static_cast<UpscaleMode>(i));
        temporal.modes[i] = {temporal.available, temporal.reason, size.width, size.height, 0};
    }
    // Reserved histories and scene copies still count against upscaling
    // budgets before a camera needs them. Reports count only live allocations.
    // The local replacement waits for the queue before releasing its old part.
    const auto totals = rasterStorage();
    const auto own = p.passes->upscaleBytes(slot);
    uint64_t pending = p.passes->pendingViewBytes(0);
    for (unsigned i = 0; i < targets.size(); ++i)
        pending += p.passes->pendingViewBytes(i + 1);
    const auto live = totals.window + totals.histories + totals.targets + pending;
    const auto local =
        (slot ? targetStorage(target) : totals.window + totals.histories) + p.passes->pendingViewBytes(slot);
    const auto room = [own](uint64_t used, uint64_t cap) {
        return cap - std::min(cap, used - std::min(own, used));
    };
    input.availableBytes =
        std::min(room(local, upscaling::viewBudget), room(live, upscaling::combinedBudget));
    if (input.request && input.request->mode != UpscaleMode::off) {
        if (const auto bytes = localMemoryHeadroom())
            input.availableBytes =
                std::min(input.availableBytes, *bytes + own - std::min(pending, *bytes + own));
    }
    auto choice = upscaling::choose(input, support);
    if (choice.active == UpscaleActive::fsr31) {
        try {
            p.passes->prepareUpscale(slot, choice.render, choice.output, choice.formatTier,
                                     input.availableBytes, input.compositeSnapshot);
        } catch (const DeviceLost&) {
            throw;
        } catch (const vk::OutOfMemory& e) {
            refusal.reason = UpscaleReason::memoryRefused;
            refusal.detail = e.what();
        } catch (const std::runtime_error& e) {
            refusal.reason = UpscaleReason::programMissing;
            refusal.detail = e.what();
        }
        if (refusal.reason != UpscaleReason::none) {
            input.refused[2] = refusal.reason;
            choice = upscaling::choose(input, support);
        }
    }
    if (choice.active != UpscaleActive::fsr31) {
        if (choice.active == UpscaleActive::temporal) {
            p.passes->releaseUpscale(slot);
            bool ready = false;
            try {
                ready = prepareDetail(target);
            } catch (const vk::OutOfMemory&) {
            }
            if (!ready) {
                for (auto& path : input.temporal) {
                    path.history = false;
                    path.reason = UpscaleReason::historyUnavailable;
                }
                choice = upscaling::choose(input, support);
            }
        }
        if (choice.active == UpscaleActive::single && choice.render != choice.output &&
            input.spatialNeedsDepth) {
            choice.render = choice.output;
            choice.reason = UpscaleReason::requiresNativeSize;
            state.detail = upscaling::choiceDetail(input, choice, support);
        }
        if (choice.active == UpscaleActive::single && choice.render != choice.output) {
            try {
                p.passes->prepareUpscale(slot, choice.render, choice.output, UpscaleFormatTier::none,
                                         input.availableBytes);
            } catch (const DeviceLost&) {
                throw;
            } catch (const std::runtime_error& e) {
                choice.render = choice.output;
                choice.reason = UpscaleReason::requiresNativeSize;
                state.detail = e.what();
                p.passes->releaseUpscale(slot);
            }
        } else {
            p.passes->releaseUpscale(slot);
        }
    }
    state.preparing = false;
    state.providerVersion = choice.active == UpscaleActive::fsr31 ? support.fsr.providerVersion : "";
    state.gpuBytes = p.passes->upscaleBytes(slot);
    if (choice.reason != UpscaleReason::requiresNativeSize || input.requiresNativeSize)
        state.detail = refusal.reason != UpscaleReason::none && choice.reason == refusal.reason
                           ? refusal.detail
                           : upscaling::choiceDetail(input, choice, support);
    return choice;
} catch (const DeviceLost& e) {
    impl_->watch.stop(e);
}
} // namespace engine::gpu
