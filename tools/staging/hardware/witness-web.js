// SPDX-License-Identifier: MIT
// Linked into the module and called before the first check. It notes what reaches the WebGPU objects of the
// browser. Kinds and words have the order of witness.hpp.
function watchWebGPU(internals) {
  const kinds = ['mark', 'create', 'destroy', 'allocate', 'free', 'pipeline', 'use', 'transition', 'alias', 'dispatch',
    'dispatchIndirect', 'begin', 'end', 'draw', 'drawIndirect', 'copy', 'stamp', 'resolve', 'submit', 'acquire', 'present'];
  const words = ['none', 'sampled', 'storage', 'color', 'copySource', 'copyTarget', 'indirect', 'vertex', 'index', 'present', 'host'];
  let events = [], issued = 0, latest, holding = false, gates = [], ready = true;
  const numbers = new WeakMap(), pictures = new WeakSet(), views = new WeakMap(), layouts = new WeakMap(), groups = new WeakMap(), passes = new WeakMap();

  const add = (kind, fields = {}) => {
    const { object = 0, other = 0, bytes = 0, before = 'none', after = before, x = 0, y = 0, z = 0 } = fields;
    events.push([kinds.indexOf(kind), object, other, bytes, words.indexOf(before), words.indexOf(after), x, y, z]);
  };
  const assign = made => {
    numbers.set(made, ++issued);
    return issued;
  };
  const use = (object, word) => add('use', { object: numbers.get(object), before: word });
  const wrap = (type, name, make) => {
    const real = type.prototype[name];
    type.prototype[name] = make(real);
  };
  const before = (type, name, note) => wrap(type, name, real => function (...args) {
    note.apply(this, args);
    return real.apply(this, args);
  });
  const after = (type, name, note) => wrap(type, name, real => function (...args) {
    const made = real.apply(this, args);
    note.call(this, made, ...args);
    return made;
  });
  // Whoever opens the gate lets the results of everything submitted before pass.
  const gated = (type, name) => wrap(type, name, real => function (...args) {
    const gate = gates.findLast(gate => gate.device === latest && !gate.opened);
    return gate ? gate.wait.then(() => real.apply(this, args)) : real.apply(this, args);
  });

  after(GPUDevice, 'createBuffer', (made, { size }) => add('create', { object: assign(made), bytes: size, x: size, y: 1 }));
  after(GPUDevice, 'createTexture', made => {
    const object = assign(made), bytes = made.width * made.height * 4;
    pictures.add(made);
    add('create', { object, x: made.width, y: made.height });
    add('allocate', { object, bytes });
  });
  after(GPUTexture, 'createView', function (made) { views.set(made, this); });
  after(GPUDevice, 'createBindGroupLayout', (made, { entries }) => layouts.set(made,
    new Map([...entries].map(entry => [entry.binding, entry.texture ? 'sampled' : 'storage']))));
  after(GPUDevice, 'createBindGroup', (made, { layout, entries }) => groups.set(made, [...entries].map(entry =>
    [views.get(entry.resource) ?? entry.resource.buffer ?? entry.resource, layouts.get(layout).get(entry.binding)])));
  for (const name of ['createComputePipeline', 'createRenderPipeline']) before(GPUDevice, name, () => add('pipeline'));
  before(GPUDevice, 'createCommandEncoder', function () { latest = this; });

  after(GPUCommandEncoder, 'beginComputePass', made => passes.set(made, {}));
  after(GPUCommandEncoder, 'beginRenderPass', (made, { colorAttachments: [color], timestampWrites }) => {
    passes.set(made, { timestampWrites });
    if (timestampWrites) add('stamp', { x: timestampWrites.beginningOfPassWriteIndex });
    add('begin', { object: numbers.get(views.get(color.view)), before: 'color', x: color.loadOp === 'load' ? 0 : 1, y: color.storeOp === 'store' ? 0 : 1 });
  });
  for (const type of [GPUComputePassEncoder, GPURenderPassEncoder])
    before(type, 'setBindGroup', function (index, group) { passes.get(this).group = group; });
  const table = pass => {
    for (const [object, word] of groups.get(passes.get(pass).group) ?? []) use(object, word);
    passes.get(pass).group = undefined;
  };
  before(GPUComputePassEncoder, 'dispatchWorkgroups', function (x, y = 1, z = 1) {
    table(this);
    add('dispatch', { x, y, z });
  });
  before(GPUComputePassEncoder, 'dispatchWorkgroupsIndirect', function (buffer, offset) {
    table(this);
    use(buffer, 'indirect');
    add('dispatchIndirect', { object: numbers.get(buffer), bytes: offset });
  });
  before(GPURenderPassEncoder, 'setVertexBuffer', function (slot, buffer) { passes.get(this).vertices = buffer; });
  before(GPURenderPassEncoder, 'setIndexBuffer', function (buffer) { passes.get(this).indices = buffer; });
  const mesh = pass => {
    table(pass);
    use(passes.get(pass).vertices, 'vertex');
    use(passes.get(pass).indices, 'index');
  };
  before(GPURenderPassEncoder, 'draw', function (x, y = 1) {
    table(this);
    add('draw', { x, y });
  });
  before(GPURenderPassEncoder, 'drawIndexed', function (x, y = 1) {
    mesh(this);
    add('draw', { x, y });
  });
  before(GPURenderPassEncoder, 'drawIndexedIndirect', function (buffer, offset) {
    mesh(this);
    use(buffer, 'indirect');
    add('drawIndirect', { object: numbers.get(buffer), bytes: offset });
  });
  before(GPURenderPassEncoder, 'end', function () {
    add('end');
    const { timestampWrites } = passes.get(this);
    if (timestampWrites) add('stamp', { x: timestampWrites.endOfPassWriteIndex });
  });
  const copy = (from, to, bytes = 0) => {
    use(from, 'copySource');
    use(to, 'copyTarget');
    add('copy', { object: numbers.get(to), other: numbers.get(from), bytes });
  };
  before(GPUCommandEncoder, 'copyBufferToBuffer', (from, start, to, at, bytes) => copy(from, to, bytes));
  before(GPUCommandEncoder, 'copyTextureToBuffer', (from, to) => copy(from.texture, to.buffer));
  before(GPUCommandEncoder, 'resolveQuerySet', (set, first, x, to) => add('resolve', { object: numbers.get(to), x }));

  before(GPUQueue, 'submit', list => {
    add('submit', { x: list.length });
    if (!holding) return;
    const gate = { device: latest, opened: false };
    gate.wait = new Promise(resolve => { gate.open = () => { gate.opened = true; resolve(); }; });
    gates.push(gate);
  });
  gated(GPUQueue, 'onSubmittedWorkDone');
  gated(GPUBuffer, 'mapAsync');
  after(GPUCanvasContext, 'getCurrentTexture', made => {
    if (!numbers.has(made)) assign(made);
    add('acquire', { object: numbers.get(made) });
  });

  // The program gives up its reference by deleting the entry. The browser keeps what pending work needs.
  internals.jsObjects = new Proxy(internals.jsObjects, {
    deleteProperty(target, key) {
      const object = numbers.get(target[key]);
      if (object) add('destroy', { object });
      if (pictures.has(target[key])) add('free', { object });
      return delete target[key];
    },
  });

  return {
    mark: x => add('mark', { x }),
    size: () => events.length,
    take(target) {
      target.set(events.flat());
      events = [];
    },
    number: ptr => numbers.get(internals.jsObjects[ptr]) ?? 0,
    hold() { holding = true; },
    open(count) {
      if (count < 0) holding = false;
      const closed = gates.filter(gate => !gate.opened);
      for (const gate of count < 0 ? closed : closed.slice(0, count)) gate.open();
    },
    lose() {
      latest.destroy();
      this.open(-1);
    },
    present(canvas) {
      const copy = new OffscreenCanvas(canvas.width, canvas.height).getContext('2d');
      copy.drawImage(canvas, 0, 0);
      const { data } = copy.getImageData(canvas.width >> 1, canvas.height >> 1, 1, 1);
      add('present', { x: data[3] === 255 ? 0 : 1, y: data[0], z: data[1] });
    },
    async renew(create) {
      ready = false;
      await create();
      ready = true;
    },
    ready: () => ready,
  };
}
