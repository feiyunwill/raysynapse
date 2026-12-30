// SPDX-License-Identifier: MIT
#include "field.hpp"
#include "field-order.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

namespace engine::gpu {
void FieldFrame::validate(FieldProgram program) const {
    static_assert(sizeof(glm::vec4) == 16);
    if (steps > maxSteps)
        throw std::invalid_argument("Field steps must be in [0,64]");
    if (program.graph ? steps != 1 : !passes.empty())
        throw std::invalid_argument("Use passes with the default step count for a graph, or steps alone");
    if (copy.tag ? (!copy.count || copy.count > FieldCopy::maxRecords || copy.first >= program.states ||
                    copy.count > program.states - copy.first)
                 : (copy.first || copy.count))
        throw std::invalid_argument("Use a nonzero tag and 1..65536 valid state records for readback");
    if (inputs.empty()) {
        if (reset || steps != 1 || !passes.empty() || copy.tag)
            throw std::invalid_argument("Field operations require inputs");
        return;
    }
    if (!program.enabled() || inputs.size() != program.inputs)
        throw std::invalid_argument("Field input count must match Quality::field.inputs");
    for (const auto& v : inputs)
        if (!(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w)))
            throw std::invalid_argument("Field inputs must be finite");
}

std::vector<detail::FieldDispatch> detail::fieldSchedule(FieldProgram program, const FieldFrame& frame) {
    std::vector<FieldDispatch> result;
    if (frame.passes.size() <= FieldFrame::maxSteps)
        result.reserve(frame.passes.size());
    passes::field::visit(program, frame, [&](unsigned, const auto& step) { result.push_back(step); });
    return result;
}
} // namespace engine::gpu

namespace engine::gpu::passes::field {
namespace {
using namespace graph;

constexpr State upload{Stage::transfer, Access::copyTarget, Layout::copyTarget};
constexpr State readback{Stage::transfer, Access::copySource, Layout::copySource};
constexpr State sample{Stage::fragment, Access::storageRead, Layout::general};
constexpr State read{Stage::compute, Access::storageRead, Layout::general};
constexpr State write{Stage::compute, Access::storageWrite, Layout::general};
constexpr State atomic{Stage::compute, Access::atomic, Layout::general};
constexpr Index state0 = 0, inputs = 2;

enum Operation : Index { initialize = 1, update, snapshot, resolve };

constexpr rhi::ByteRange records(unsigned first, unsigned count) {
    return {Bytes(first) * sizeof(glm::vec4), Bytes(count) * sizeof(glm::vec4)};
}

// Version numbers are batch-local. Import the last submitted contents as
// version zero. Keep the arena partition sparse even for multi-million-record
// hosts, splitting reads and atomics only at actual changes of version.
struct Arena {
    std::map<unsigned, Index> versions{{0, 0}};
    Index next = 0;

    void assign(Pass& pass, FieldRange range, State state, Index previous = none) {
        const auto end = range.first + range.count;
        const auto tail = std::prev(versions.upper_bound(end))->second;
        versions.erase(versions.lower_bound(range.first), versions.lower_bound(end));
        versions.emplace(end, tail);
        versions.emplace(range.first, ++next);
        pass.uses.push_back({{state0, next}, records(range.first, range.count), state, previous});
    }

    void use(Pass& pass, FieldRange range, State state) {
        const auto end = range.first + range.count;
        for (auto first = range.first; first < end;) {
            const auto upper = versions.upper_bound(first);
            const auto prior = std::prev(upper)->second;
            const auto stop = upper == versions.end() ? end : std::min(end, upper->first);
            if (state == atomic)
                assign(pass, {first, stop - first}, state, prior);
            else
                pass.uses.push_back({{state0, prior}, records(first, stop - first), state});
            first = stop;
        }
    }
};

struct Recording {
    Batch batch;
    const FieldProgram program;
    const rhi::Domain domain;
    const rhi::ByteRange states;
    std::array<Index, 2> version{};
    Arena arena;

    Recording(FieldProgram p, rhi::Domain owner) : program(p), domain(owner), states(records(0, p.states)) {
        batch.explicitOrder = true;
    }

    void bind(Index slot, rhi::ByteRange bytes, bool valid, bool writable) {
        // One immutable native allocation per slot, pinned by the field owner.
        const rhi::Identity id{domain, slot, 1};
        const auto flags = allow(Access::storageRead) | allow(Access::copyTarget) |
                           (writable ? allow(Access::storageWrite) | allow(Access::atomic) |
                                           allow(Access::copySource)
                                     : 0u);
        batch.resources.push_back({Kind::buffer, id, id, bytes, bytes.size, flags, {},
                                   Boundary{0, valid, sample, sample, {}}});
    }

    Pass& append(Operation kind, Effect effect, unsigned occurrence = 0, unsigned count = 1) {
        const auto id = Index(kind);
        return batch.passes.emplace_back(Pass{{id, 0, occurrence}, id, id, {count, 1}, {}, {}, effect});
    }

    void begin(const Plan& plan, bool valid) {
        for (unsigned i = 0; i < plan.buffers; ++i)
            bind(i, states, valid, true);
        if (plan.upload || plan.clearInputs)
            bind(inputs, records(0, program.inputs), false, false);
        if (!plan.upload && !plan.clearInputs && !plan.clearStates)
            return;
        auto& setup = append(initialize, Effect::history);
        if (plan.upload || plan.clearInputs)
            setup.uses.push_back({{plan.buffers, 1}, records(0, program.inputs), upload});
        if (plan.clearStates) {
            if (program.graph)
                arena.assign(setup, {0, program.states}, upload);
            else
                for (unsigned i = 0; i < plan.buffers; ++i)
                    setup.uses.push_back({{i, ++version[i]}, states, upload});
        }
    }

    void dispatch(const Step& step, std::span<const FieldRange> bindings, unsigned buffers) {
        const auto index = Index(batch.passes.size());
        auto& pass = append(update, Effect::history, step.node, step.groups);
        // visit() already refused unordered host conflicts. Preserve its stable
        // tie-break for every API, including disjoint nodes and repeated kernels.
        pass.after.push_back(index - 1);
        pass.uses.push_back({{buffers, 1}, records(0, program.inputs), read});
        if (program.graph) {
            for (const auto& range : bindings)
                if (range.access == FieldAccess::write)
                    arena.assign(pass, range, write);
                else
                    arena.use(pass, range, range.access == FieldAccess::atomic ? atomic : read);
        } else {
            pass.uses.push_back({{step.source, version[step.source]}, states, read});
            pass.uses.push_back({{step.target, ++version[step.target]}, states, write});
        }
    }

    void consume(const Plan& plan, bool copy) {
        const auto index = Index(batch.passes.size());
        auto& pass = copy ? append(snapshot, Effect::readback) : append(resolve, Effect::publish);
        if (index)
            pass.after.push_back(index - 1);
        if (!copy && plan.upload)
            pass.uses.push_back({{plan.buffers, 1}, records(0, program.inputs), sample});
        const auto state = copy ? readback : sample;
        const FieldRange range = copy ? FieldRange{plan.copy.first, plan.copy.count} : FieldRange{0, program.states};
        if (program.graph)
            arena.use(pass, range, state);
        else
            pass.uses.push_back({{plan.result, version[plan.result]}, records(range.first, range.count), state});
    }

    void finish(Plan& plan, std::uint64_t serial, std::span<const Step> steps) {
        if (plan.copy.tag && plan.copyBeforeResolve)
            consume(plan, true);
        consume(plan, false);
        if (plan.copy.tag && !plan.copyBeforeResolve)
            consume(plan, true);

        std::array<Live, 3> current{};
        for (std::size_t i = 0; i < batch.resources.size(); ++i)
            current[i] = {batch.resources[i], serial};
        plan.compiled = compile(batch, {domain, serial, std::span(current).first(batch.resources.size())});
        plan.steps.reserve(steps.size());
        for (auto i : plan.compiled.order) {
            const auto id = batch.passes[i].name;
            if (id.id == update)
                plan.steps.push_back(steps[id.occurrence]);
        }
    }
};
} // namespace

Plan Schedule::prepare(FieldProgram definition, const FieldFrame& frame, Policy mode, Bindings current) {
    pending = false;
    if (!definition.inputs || !definition.states || definition.inputs > FieldProgram::maxRecords ||
        definition.states > FieldProgram::maxRecords || mode > Policy::implicitBeforeResolve ||
        mode < Policy::retainAfterResolve)
        throw std::invalid_argument("Invalid field program or policy");
    frame.validate(definition);
    const auto [first, second] = current.states;
    if (!current.inputs || !first || current.inputs == first || current.inputs == second || first == second ||
        bool(second) == definition.graph)
        throw std::invalid_argument("Missing or aliased field buffers");
    if (initialized && (current != objects || program.inputs != definition.inputs ||
                        program.states != definition.states || program.graph != definition.graph || policy != mode))
        throw std::invalid_argument("Changed persistent field bindings, program or policy");
    if (serial == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("Field recordings exhausted");

    Plan plan;
    plan.owner = session.domain();
    plan.serial = ++serial;
    plan.upload = !frame.inputs.empty();
    plan.copyBeforeResolve = mode != Policy::retainAfterResolve;
    plan.buffers = definition.graph ? 1u : 2u;
    plan.copy = frame.copy;
    const auto valid = initialized || mode == Policy::implicitBeforeResolve;
    plan.clearInputs = !initialized && !plan.upload && mode == Policy::retainAfterResolve;
    plan.clearStates = !valid || frame.reset;
    plan.start = plan.clearStates && mode != Policy::retainAfterResolve ? 0u : source;
    plan.result = plan.start;

    Recording recording(definition, plan.owner);
    recording.begin(plan, valid);
    std::vector<Step> steps;
    if (definition.graph) {
        // visit checks the bound before any node is emitted.
        if (frame.passes.size() <= FieldFrame::maxSteps)
            steps.resize(frame.passes.size());
        visit(definition, frame, [&](unsigned i, const auto& dispatch) {
            steps[i] = {i, 0, 0, (dispatch.words[3] + 63) / 64, dispatch};
            recording.dispatch(steps[i], frame.passes[i].bindings, plan.buffers);
        });
    } else {
        const auto count = plan.upload ? frame.steps : 0u;
        steps.resize(count);
        for (unsigned i = 0; i < count; ++i) {
            auto& step = steps[i];
            step = {i, plan.result, 1 - plan.result, (definition.states + 63) / 64, {}};
            step.dispatch.words = {definition.inputs, definition.states, i, count};
            recording.dispatch(step, {}, plan.buffers);
            plan.result = step.target;
        }
    }
    recording.finish(plan, serial, steps);
    objects = current;
    program = definition;
    policy = mode;
    pending = true;
    return plan;
}

void Schedule::check(const Plan& plan, Bindings current) const {
    if (!pending || serial != plan.serial || !session.accepts(plan.owner) || objects != current)
        throw std::invalid_argument("Stale or foreign field recording");
}

void Schedule::submitted(const Plan& plan) noexcept {
    if (!pending || serial != plan.serial || !session.accepts(plan.owner))
        return;
    source = plan.result;
    initialized = true;
    pending = false;
}
} // namespace engine::gpu::passes::field
