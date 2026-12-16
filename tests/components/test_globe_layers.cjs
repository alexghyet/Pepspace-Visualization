"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const geometry = require("../../pepspace/components/globe/frontend/globe_geometry.js");

// Exercise the pinned scale generator and sprite visualizer without creating a WebGL renderer.
const THREE = require("../../pepspace/components/globe/frontend/vendor/three.min.js");
const vendor = vm.createContext({window: {THREE}, document: {createElement: () => ({})}});
vm.runInContext(fs.readFileSync(require.resolve("../../pepspace/components/globe/frontend/vendor/scatter-gl.min.js"), "utf8"), vendor);
const pinnedScatterGL = vendor.window.ScatterGL.prototype;

const elements = new Map();
function element(id) {
  if (!elements.has(id)) elements.set(id, {
    style: {setProperty() {}}, addEventListener(type, callback) { this[type] = callback; }, setAttribute() {},
    clientWidth: 600, clientHeight: 600, scrollHeight: 700, value: "front",
  });
  return elements.get(id);
}
let viewer;
const sent = [];
class Scatter {
  constructor(node, options) {
    viewer = this;
    this.options = options;
    this.styles = {point: {}, fog: {enabled: false}, sprites: {minPointSize: 2}};
    this.selectedPointIndices = new Set();
    this.hoverPointIndex = null;
    this.generatePointScaleFactorArray = pinnedScatterGL.generatePointScaleFactorArray;
    this.scatterPlot = {scene: new THREE.Scene(), renderer: {setClearColor() {}}};
    pinnedScatterGL.initializePointVisualizer.call(this).setScene(this.scatterPlot.scene);
  }
  render(dataset) { this.updateDataset(dataset); }
  updateDataset(dataset) {
    this.dataset = dataset;
    this.pointVisualizer.onPointPositionsChanged(new Float32Array(dataset.points.flat()));
  }
  select(indices) { this.selectedPointIndices = new Set(indices); }
  setPointColorer(fn) { this.colorer = fn; }
  setHoverPointIndex(index) { this.hoverPointIndex = index; }
  setSequences() {}
  setPanMode() {}
  stopOrbitAnimation() {}
  resize() {}
}
Scatter.Dataset = class {
  constructor(points, metadata) { this.points = points; this.metadata = metadata; }
};
const context = vm.createContext({
  document: {getElementById: element, documentElement: element("root")},
  window: {matchMedia: () => ({addEventListener() {}}), addEventListener() {}, parent: {postMessage: msg => sent.push(msg)}},
  ScatterGL: Scatter, THREE, PeptideGlobeGeometry: geometry,
  requestAnimationFrame() {}, queueMicrotask: fn => fn(), console,
});
vm.runInContext(fs.readFileSync(require.resolve("../../pepspace/components/globe/frontend/globe.js"), "utf8"), context);
const input = {
  revision: "same-projection", selection_revision: "initial", selected_indices: [], selected_only: true,
  point_size: 3, opacity: .7, show_globe: true, show_axes: false,
  points: [[.1, .2, .3], [.4, .5, .6], [.7, .8, .9]],
  metadata: [
    {row_index: 0, id: "duplicate", is_amp: true, role: "Reference", visible: true, opacity: .2, point_size: 2},
    {row_index: 1, id: "duplicate", is_amp: false, role: "New", visible: true, opacity: 1, point_size: 6, point_symbol: "diamond"},
    {row_index: 2, id: "other", is_amp: null, role: "New", visible: true, opacity: 1, point_symbol: "diamond"},
  ],
};
function render() { context.input = input; vm.runInContext("render(input, null)", context); }
function scales() {
  return Array.from(viewer.generatePointScaleFactorArray(viewer.dataset).slice(0, 3), value => +value.toFixed(3));
}
render();
const fullBounds = JSON.stringify(viewer.dataset.points.slice(3, 5));
assert.equal(viewer.colorer(0, new Set(), null), "rgba(0,0,255,0.2)");
assert.equal(viewer.colorer(1, new Set(), null), "rgba(255,0,0,1)");
const symbols = () => Array.from(viewer.pointVisualizer.points.geometry.getAttribute("peptideDiamond").array.slice(0, 3));
assert.deepEqual(symbols(), [0, 1, 1]);
for (const material of [viewer.pointVisualizer.renderMaterial, viewer.pointVisualizer.pickingMaterial]) {
  assert.match(material.vertexShader, /vPeptideDiamond = peptideDiamond/);
  assert.match(material.fragmentShader, /center\.x \+ center\.y < 0\.5/);
}
assert.deepEqual(scales(), [.667, 2, 1]);
viewer.select([1]);
viewer.setHoverPointIndex(2);
assert.deepEqual(scales(), [.667, 3.3, 1.8]);
const originalDataset = viewer.dataset;
input.metadata[1].point_size = 9;
render();
assert.equal(viewer.dataset, originalDataset);
assert.deepEqual(scales(), [.667, 3, 1.8]);
input.metadata[0].visible = false;
render();
assert.equal(vm.runInContext("displayedMetadata.length", context), 2);
assert.deepEqual(symbols(), [1, 1, 0]);
assert.deepEqual(scales().slice(0, 2), [3, 1]);
assert.equal(JSON.stringify(viewer.dataset.points.slice(2, 4)), fullBounds);
const sameSizeGeometry = viewer.pointVisualizer.points.geometry;
input.metadata[0].visible = true;
input.metadata[2].visible = false;
render();
assert.equal(viewer.pointVisualizer.points.geometry, sameSizeGeometry);
assert.deepEqual(symbols(), [0, 1, 0]);
assert.match(viewer.pointVisualizer.pickingMaterial.fragmentShader, /vPeptideDiamond/);
input.metadata[0].visible = false;
input.metadata[2].visible = true;
render();
viewer.options.onSelect([0]);
assert.equal(sent.at(-1).value.selected_indices[0], 1); // Global row, not local index 0.
input.metadata.forEach(row => { row.visible = false; });
render();
assert.equal(vm.runInContext("displayedMetadata.length", context), 0);
assert.equal(JSON.stringify(viewer.dataset.points.slice(0, 2)), fullBounds);
input.metadata.forEach(row => { row.visible = true; });
input.selected_indices = [1];
render();
assert.equal(vm.runInContext("displayedMetadata.length", context), 1);
assert.equal(vm.runInContext("displayedMetadata[0].row_index", context), 1);
// Styling must update even if the displayed geometry is unchanged.
input.metadata[1].color = "#008800";
input.metadata[1].opacity = .5;
input.metadata[1].sequence_length = 4;
input.metadata[1].hover_metadata = {"assay pH": "6.20", "notes": "", "raw label": "<sample>"};
render();
assert.equal(viewer.colorer(0, new Set(), null), "rgba(0,136,0,0.5)");
viewer.options.onHover(0);
assert.match(element("details").textContent, /Length: 4.*assay pH: 6\.20.*raw label: <sample>/);
assert.doesNotMatch(element("details").textContent, /notes:/);
input.metadata[1].hover_metadata = {};
render();
assert.doesNotMatch(element("details").textContent, /assay pH/);

input.metadata[0].visible = false;
input.selected_indices = [0, 1];
render();
assert.equal(element("selection-count").textContent, "1 shown · 2 selected · 1 selected hidden");
viewer.options.onSelect([]);
assert.equal(sent.at(-1).value.clear_all, false);
assert.equal(element("selection-count").textContent, "1 shown · 1 selected · 1 selected hidden");

input.selected_indices = [0];
render();
assert.equal(vm.runInContext("displayedMetadata.length", context), 0);
assert.equal(element("selection-count").textContent, "0 shown · 1 selected · 1 selected hidden");
assert.equal(element("clear").disabled, false);
element("clear").click();
assert.equal(sent.at(-1).value.clear_all, true);
assert.equal(sent.at(-1).value.selected_indices.length, 0);
assert.equal(element("clear").disabled, true);
console.log("Globe layer checks passed: stable bounds, alpha, source row selection, hidden counts, and explicit clears.");
