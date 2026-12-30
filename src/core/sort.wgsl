// STUB — LSD radix sort, 8-bit digits, 32-bit keys, (key, value) pairs.
// Layouts: src/gpu/layout.ts. Wiring: src/gpu/splat-renderer.ts.
//
// The TS side runs SORT_PASSES (4) digit passes in one compute pass. Each digit pass is
// three dispatches, all sharing this bind group layout:
//
//   histogram  dispatch numBlocks workgroups (2D if > 65535)
//   scan       dispatch 1 workgroup  (SORT_SCAN_WORKGROUPS in layout.ts; change it there
//              if you write a multi-workgroup scan)
//   scatter    dispatch numBlocks workgroups (2D if > 65535)
//
// Ping-pong: pass p reads buffers A and writes B when p is even, the reverse when odd.
// With 4 passes the sorted result ends up back in A: the values A buffer is what
// splat.wgsl reads as sortedIndices.
//
// Each workgroup owns one block of BLOCK_SIZE consecutive elements.

override WG_SIZE: u32 = 256u;
override ELEMENTS_PER_THREAD: u32 = 4u;
override BLOCK_SIZE: u32 = WG_SIZE * ELEMENTS_PER_THREAD;
const RADIX: u32 = 256u;

struct SortParams {
  count: u32,       // number of (key, value) pairs
  shift: u32,       // bit offset of this pass's digit: 0, 8, 16, 24
  numBlocks: u32,   // ceil(count / BLOCK_SIZE)
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: SortParams;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valuesIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> valuesOut: array<u32>;
// RADIX * numBlocks counters, digit-major: histograms[digit * numBlocks + block].
// That ordering means one exclusive scan over the whole array gives every
// (digit, block) its global output offset.
@group(0) @binding(5) var<storage, read_write> histograms: array<u32>;

fn blockIndex(wid: vec3<u32>, nwg: vec3<u32>) -> u32 {
  // Dispatch contract: matches the 2D dispatch on the TS side.
  return wid.x + wid.y * nwg.x;
}

@compute @workgroup_size(WG_SIZE)
fn histogram(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let block = blockIndex(wid, nwg);
  if (block >= params.numBlocks) { return; }
  // TODO: count this block's digits ((key >> shift) & 0xFF) into histograms.
}

@compute @workgroup_size(WG_SIZE)
fn scan(@builtin(local_invocation_index) lid: u32) {
  // TODO: exclusive prefix sum over histograms[0 .. RADIX * numBlocks], in place.
}

@compute @workgroup_size(WG_SIZE)
fn scatter(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let block = blockIndex(wid, nwg);
  if (block >= params.numBlocks) { return; }
  // TODO: write each (key, value) to keysOut/valuesOut at its scanned offset.
  //       LSD radix sort is only correct if each pass is STABLE: elements with the same
  //       digit must keep their relative order from the previous pass.
}
