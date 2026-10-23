# Full-resolution masking plan

How a tone mask's edge will be placed from the full-resolution picture rather than from
the 480-pixel proxy, so Dodge & Burn's TONE MASK and a Curve mask's tone part hold an
edge the way other editors' range masks do. Planned for **0.3.0**.

**Status, 2026-10-13: planned, nothing built.** 0.2.5 shipped the first step
(`a3b843e`, "Cut tone masks at every pixel, not on the proxy"): the range is now cut at
every rendered pixel, so its edge no longer stair-steps. What this plan is about is what
that commit left, recorded in `docs/known-limitations.md`: where the edge falls is still
the proxy's to say.

## 1. What is wrong after 0.2.5

The proxy is 480 pixels on the long edge, so one proxy pixel is 16 pixels of a 40 MP
negative and 24 of a 100 MP one. Everything a range knows about the picture is averaged
over that square.

- **The edge sits near the picture's edge, not on it.** Against a hard edge, the mask's
  edge can be up to one proxy pixel away, and shows as a rim of the adjustment: a dodge
  that stops short of the mug's rim, or spills a little onto the table beside it. Smooth
  since 0.2.5, but visibly not where the edge is at 100%.
- **Anything thinner than a proxy pixel cannot be selected.** A dark branch against the
  sky, a wire, lettering on the mug: the proxy averages each into its surroundings, so no
  range can take it alone.
- **Edge-aware off does not read pixels.** It is meant to select "every dark pixel in
  the frame", and it selects every dark proxy pixel.
- **The eyedropper and the island work at the proxy's resolution too.** A subject a few
  pixels across is sampled with its surroundings, and an island's cut follows the proxy.

What is right and must be kept:

- **The mask is the same at every zoom and in the print.** It is worked out in source
  space at a fixed size, so the screen never shows a mask the export does not print.
- **Edge-aware selects regions.** "Zone III" means the shadowed wall, not every dark
  pixel on it, and the texture inside a region stays whole.
- **It is cheap and stays off the frame loop.** A range costs under half a millisecond
  on the zone worker, and a brush stroke never touches it.

## 2. What the other editors do

Researched on 2026-10-13, mostly from source.

- **vkdt.** The `mask` module evaluates its envelope (two smoothsteps, the same shape as
  `ZoneMask::select`) on every full-resolution pixel. Refinement is a separate `guided`
  module, a guided filter at full resolution whose wide blurs run on half-size copies
  and come back up with Catmull-Rom. A drawn mask is fed through it with the picture as
  the guide, which is how its brush follows edges.
  <https://github.com/hanatos/vkdt/tree/master/src/pipe/modules>
- **darktable, parametric masks.** Cut per pixel at the pipeline's resolution, then
  refined in order: details threshold, feathering (a guided filter on the mask, with the
  module's input or output as the guide), blur, opacity, contrast.
  <https://docs.darktable.org/usermanual/development/en/darkroom/masking-and-blending/masks/refinement-controls/>
- **darktable, tone equalizer**, the closest thing to our tone masks. It smooths the
  luminance with a guided filter guided by itself, as Edge-aware does, but in He and
  Sun's fast form: the filter's coefficients are worked out on a copy four times smaller,
  blended up bilinearly, and applied to every full-resolution pixel. It can posterize the
  guide in EV steps first, so texture inside a step does not count as an edge. The
  correction is then a smooth curve over EV bands, never a steep cut. Radii scale with
  the zoom, so the darkroom's mask is worked out at the view's resolution.
  <https://github.com/darktable-org/darktable/blob/master/src/common/fast_guided_filter.h>,
  <https://github.com/darktable-org/darktable/blob/master/src/iop/toneequal.c>
- **RawTherapee.** Its guided filter is the same fast form, shrinking up to five times.
  Its tone equalizer (from ART, after darktable's) filters at full resolution in log
  space, with an optional pass that posterizes luminance into fifth-of-a-stop steps and
  filters again guided by the original. Corrections again come from smooth bands.
  <https://github.com/RawTherapee/RawTherapee/blob/dev/rtengine/guidedfilter.cc>,
  <https://github.com/RawTherapee/RawTherapee/blob/dev/rtengine/iptoneequalizer.cc>

**What they share:** the cut, and anything that decides where an edge falls, happens at
the resolution being rendered. What none of them has is our fixed-size mask: darktable
and RawTherapee scale radii to the view, so a mask can differ slightly between screen
and export.

## 3. What the 0.2.5 experiments showed

A throwaway test in `raw-core/tests` loaded corpus raws through the public API
(`SensorImage::load`, `scene::decode`, `derive_luminance`), built the proxy and basis,
and wrote crops at 100–300% as PNGs with the `png` dev-dependency. Subjects: the mug
(`20251114_nyc_0001_crc_home.dng`, ISO 800, a range under about L\* 40) and the cliff's
tree line (`L1000016.DNG`). Rebuild it the same way for Phase 0.

| Tried | Edge | Texture inside a region | Verdict |
|---|---|---|---|
| Cut at proxy pixels, blended up (0.2.4) | stairs a proxy pixel high | whole | the bug |
| Blend the tones, cut per pixel (shipped in 0.2.5) | smooth, up to a proxy pixel off | whole | the fix |
| The same, Catmull-Rom instead of bilinear | smoother curves | whole | small polish, left for this plan |
| Fast guided filter against full-res EV | on the mug's outline | **rock face turned into contour lines** | not as-is |
| The same, only where regions meet | follows the treetops | mostly whole | **grain draws the edge at ISO 800**, holes |
| A proxy four times finer | steps of 4 px | finer, and different | 16× the cost, selections change |
| An antialiased cut on the proxy | soft, lumpy | whole | worse than the fix |

The lesson in the fourth and fifth rows: **a steep range cut against full-resolution
pixels turns whatever varies at full resolution into edge.** At an edge that is what we
want; in texture it posterizes, and on a noisy file it is grain. darktable and
RawTherapee get away with it because their curves are gentle. Ours can be a cliff, so
the design has to decide *where* full-resolution detail is allowed into the cut, and
take the noise out of it first.

## 4. Goals

1. **The edge lies on the picture's edge**, within a pixel or two at the print's
   resolution, wherever a range meets a hard edge.
2. **Edge-aware still selects regions.** Texture inside a region at the range's tones
   stays selected; no contour lines.
3. **Grain does not draw the edge.** An ISO 800 file's mask edge is as clean as an ISO
   100 file's.
4. **The same mask at every zoom and in the print**, to within a screen pixel.
5. **Cheap.** A ruler drag still follows within a frame, the frame loop stays cheap,
   and a 100 MP export (the corpus's `DSCF0256-plevack.RAF`, 11648 × 8736) stays
   bounded and is checked in `raw-gpu/src/limits.rs` before wgpu sees it.
6. **Prints already made do not change** unless the photographer asks (§7, question 1).

Not goals: subject detection, color ranges, AI masks.

## 5. Design

### The recommendation: snap at region boundaries, against a quiet guide

Keep the proxy for **which region** a range selects, and use the full-resolution
picture only for **where its edge falls**:

1. **A guide.** One full-resolution (region-sized) texture per render: the picture as
   it enters Dodge & Burn, in EV, lightly denoised (a small Gaussian or a bilateral of
   one or two pixels). One per render, shared by every mask, made by one cheap pass. It
   is what the cut reads detail from, so grain is out of it before the cut sees it.
2. **A snap weight, from the proxy.** Where the regional EV itself changes steeply (a
   boundary between regions, not texture inside one), the weight is one; elsewhere it is
   zero. Worked out on the zone worker with the rest of the mask and uploaded as one more
   layer, like an island's weight.
3. **The cut.** At each pixel: the regional tone blended from the proxy, plus the snap
   weight times the detail the proxy averaged away (the guide minus the guide blended
   back down to the proxy), then the trapezoid. Inside a region the snap is zero and the
   mask is exactly 0.2.5's. At a boundary the guide moves the edge onto the picture's.

This keeps a mask a lookup at a point, as `mask_at` is now, plus one shared texture.
No per-mask full-resolution textures and no wide aprons.

### The alternative: cut, then feather against the picture

darktable's and vkdt's way: cut per pixel as 0.2.5 does, then run a guided filter over
the mask at full resolution with the picture as the guide, a radius of a proxy pixel or
two. It is well understood and snaps edges with its own smoothing. The cost is that each
mask becomes a full-resolution texture made by its own pass with a blur apron, so masks
leave `mask_at` and become graph nodes, and memory grows with the number of masks
(24 at most) times the region. Prototype it beside the recommendation in Phase 0 and keep
it if it is clearly better on texture and grain.

### What this needs from the rest of the app

- **The guide where masks are read.** The Dodge & Burn pass has it already: its input
  is the picture entering Dodge & Burn. The Curve pass and the display pass (the mask
  view) do not, so `raw-graph` gives both a second input, the guide, which is pointwise
  and needs no apron. The display pass's second slot is taken by clipping, so it needs
  a third binding.
- **A CPU copy of the cut.** `PreparedMask::at` gains the guide value at the point. The
  curve editor's histogram and the point sampler then need that value: decide whether
  they read it back from the GPU or compute it on the CPU from the luminance and the
  exposure (Contrast Mask makes the second expensive). §7, question 4.
- **Catmull-Rom blending**, the polish 0.2.5 left out, fits here: 16 reads per lookup
  instead of 4, so measure it with the rest.

## 6. Features, in build order

Each phase passes `cargo clippy --workspace --all-targets --locked -- -D warnings` and
`cargo test --workspace --locked`, and the GPU tests run on a real adapter. Source
comments name the feature, never a phase number (`raw-app/tests/milestone_references.rs`).

### Phase 0: prototype and decide

Rebuild the 0.2.5 probe (§3) and try the recommendation and the alternative on the mug,
the cliff, a textured wall and the noisiest file in the corpus. Measure, rather than
judge by eye alone:

- **Edge distance:** on a synthetic slanted edge at 16 negative pixels to one proxy
  pixel, how far the mask's half-way line is from the true edge. Today, up to a proxy
  pixel; the goal is one or two pixels.
- **Texture integrity:** a textured region at the range's tones; the share of it the mask
  keeps above 0.9.
- **Grain:** the same edge with sensor-like noise added; how many isolated specks the
  edge throws off.
- **Cost:** per frame on the GPU, per change on the worker, and memory, at a 2560 × 1600
  view and a 100 MP export.

Write the result into this plan's status section before building.

### Phase 1: the guide

The shared guide texture and its pass, carried to the Dodge & Burn, Curve and display
passes. Nothing visible changes. Tests: the guide agrees with a CPU reference; its memory
is checked in `limits.rs`; the cost is measured.

### Phase 2: snapped edges

The snap weight on the zone worker, its layer, the cut in `zone_mask.wgsl` and its CPU
copy. Tests: GPU against `PreparedMask::at` at 4× and 16× the proxy; the Phase 0 metrics
as assertions (edge distance, texture integrity, grain); the 0.2.5 staircase test still
passing.

### Phase 3: pixels when Edge-aware is off

With Edge-aware off, cut the guide itself, so a range reads pixels and a branch against
the sky can be selected. The guide's denoising decides how much grain this keeps;
Diffusion stays the photographer's way to soften it.

### Phase 4: the eyedropper and the island

The eyedropper samples the guide, so a small subject is read as itself. The island keeps
growing on the proxy (a flood fill at full resolution would cost hundreds of times
more), but its weight snaps to the picture's edge like a range's.

### Phase 5: compatibility and controls

The sidecar field §7 decides on, `SCHEMA_VERSION`, and `written_schema` so only files
that use it move to the new version. The control, if there is one. CHANGELOG lines,
README's pipeline line, ARCHITECTURE.md's rows, and `docs/known-limitations.md` updated:
the proxy entry removed or rewritten, whatever this plan leaves recorded.

## 7. Open questions

1. **Old edits.** Snapping changes how a saved mask prints along its edges. Keep 0.2.5's
   edge for masks saved before (a field marks the new ones, as the brush's Feather
   change did with Core and Bell, so prints already made do not change), or give every
   mask the better edge? The brush precedent says keep.
2. **A control?** Always on, a switch beside Edge and Diffusion, or a slider for how far
   an edge may move toward the picture's?
3. **Edge-aware off:** truly per pixel (Phase 3), or keep it regional at the proxy and
   leave thin features to the brush?
4. **The histogram's and the point sampler's guide value:** read back from the GPU, or
   worked out on the CPU?
5. **The proxy's size:** keep 480 for regions, now that the edge no longer depends on
   it, or raise it for finer regions at a measured cost?
6. **The mask view zoomed out** is worked out at the view's resolution. Is "the same to
   within a screen pixel" good enough, or should the view read a full-resolution mask?
