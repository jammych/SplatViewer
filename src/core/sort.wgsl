// LSD radix sort, 8-bit digits, 32-bit keys, (key, value) pairs.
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
override RADIX: u32 = 256u;
override RADIX_BITS: u32 = u32(log2(f32(RADIX)));
override BIT_MASKS: u32 = BLOCK_SIZE * RADIX_BITS / 32u;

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

var<workgroup> wg_counter: array<atomic<u32>, WG_SIZE>;
var<workgroup> wg_digits: array<u32, BLOCK_SIZE>;
var<workgroup> wg_bit_masks: array<atomic<u32>, BIT_MASKS>; 
var<workgroup> wg_row_totals: array<u32, WG_SIZE>;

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
  
  // count this block's digits ((key >> shift) & 0xFF) into histograms.
  let base_idx = block * BLOCK_SIZE + lid * ELEMENTS_PER_THREAD;
  for (var i:u32 = 0; i < ELEMENTS_PER_THREAD; i++) {
    let idx = base_idx + i;
    if (idx >= params.count) { continue; }

    let value = keysIn[idx];
    let digit = (value >> params.shift) & 0xFF;
    atomicAdd(&wg_counter[digit], 1u);
  }

  workgroupBarrier();
  histograms[lid * params.numBlocks + block] = atomicLoad(&wg_counter[lid]);
}

@compute @workgroup_size(WG_SIZE)
fn scan(@builtin(local_invocation_index) lid: u32) {
  // exclusive prefix sum over histograms[0 .. RADIX * numBlocks], in place.

  let base_idx = lid * params.numBlocks;

  // sum each thread totals
  var row_sum = 0u;
  for (var i:u32 = 0; i < params.numBlocks; i++)
  {
    row_sum += histograms[base_idx + i];
  }

  wg_row_totals[lid] = row_sum;
  workgroupBarrier();

  // exclusive scan on totals
  if (lid == 0)
  {
    var prefix_row_sum = 0u;
    for (var i:u32 = 0; i < RADIX; i++)
    {
      prefix_row_sum += wg_row_totals[i];
      wg_row_totals[i] = prefix_row_sum - wg_row_totals[i];
    }
  }

  workgroupBarrier();

  // update prefix sum on each histogram
  var prefix_sum = wg_row_totals[lid];
  for (var i:u32 = 0; i < params.numBlocks; i++)
  {
    let cnt = histograms[base_idx + i];
    prefix_sum += cnt;
    histograms[base_idx + i] = prefix_sum - cnt;
  }
}

@compute @workgroup_size(WG_SIZE)
fn scatter(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(num_workgroups) nwg: vec3<u32>,
  @builtin(local_invocation_index) lid: u32,
) {
  let block = blockIndex(wid, nwg);
  if (block >= params.numBlocks) { return; }
  // write each (key, value) to keysOut/valuesOut at its scanned offset.
  // LSD radix sort is only correct if each pass is STABLE: elements with the same
  // digit must keep their relative order from the previous pass.

  let base_idx = block * BLOCK_SIZE + lid * ELEMENTS_PER_THREAD;

  // RADIX masks in sequence (0..7 for 0..31 elements)
  for (var i:u32 = 0; i < ELEMENTS_PER_THREAD; i++) {
    let idx = base_idx + i;
    if (idx >= params.count) { continue; }
    
    let digit = (keysIn[idx] >> params.shift) & 0xFF;
    let e_idx = lid * ELEMENTS_PER_THREAD + i;
    let bit_group = e_idx / 32u * RADIX_BITS;
    let bit_idx = e_idx % 32u;

    for (var s:u32 = 0; s < RADIX_BITS; s++)
    {
      let b = (digit >> s) & 0x1;
      if (b == 1u) {
        atomicOr(&wg_bit_masks[bit_group + s], 1u << bit_idx);
      }
    }
  }

  workgroupBarrier();

  // do count of digits
  for (var i:u32 = 0; i < ELEMENTS_PER_THREAD; i++) {
    let idx = base_idx + i;
    if (idx >= params.count) { continue; }

    let value = keysIn[idx];
    let digit = (value >> params.shift) & 0xFF;
    var rank = 0u;

    let mask_groups = (lid * ELEMENTS_PER_THREAD + i) / 32u;
    let bit_idx = (lid * ELEMENTS_PER_THREAD + i) % 32u;
    for (var j:u32 = 0; j <= mask_groups; j++)
    {
      var cnt_mask = 0xFFFFFFFFu;
      for (var s:u32 = 0; s < RADIX_BITS; s++)
      {
        var mask = atomicLoad(&wg_bit_masks[j * RADIX_BITS + s]);
        // check if we need to invert the mask
        if (((digit >> s) & 0x1) == 0u) {
          mask = ~mask;
        }
        cnt_mask &= mask;
      }
      // handle the final mask to count up to idx
      if (j == mask_groups) {
        cnt_mask &= ((1u << bit_idx) - 1);
      }
      rank += countOneBits(cnt_mask);
    }

    let idx_out = histograms[digit * params.numBlocks + block] + rank;
    keysOut[idx_out] = value;
    valuesOut[idx_out] = valuesIn[base_idx + i];
  }
}
