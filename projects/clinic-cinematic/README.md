# Clinic cinematic dolly (IMG_2606)

**Brief:** *Cinematic slow dolly shot through a modern bright dental clinic, white and soft
blue interior, natural daylight, shallow depth of field, premium commercial style, 4K,
vertical 9:16.*

**Source:** `IMG_2606.MOV`, an iPhone 15 Pro clip: 1080x1920, 59.94 fps, 10.2 s,
locked off on a tripod. The dentist sits beside the dental unit and explains an X-ray
on the laptop.

The camera never moved, so the brief's look is built in post from this footage. The
shot stays the same, a dentist explaining an X-ray; it is not a walk-through of the
clinic.

| Brief | How it is done |
|---|---|
| Slow dolly | An eased push-in over the whole clip. Near pixels scale to 1.18x and the back wall to 1.11x, so the foreground grows faster than the background. That parallax makes it read as camera movement rather than a zoom. It is anchored near the right edge so the dentist's face is never cropped. |
| Shallow depth of field | Per-frame depth from Depth Anything V2 (small, ONNX). Depth edges are snapped to the image with a guided filter. The background blur is done in linear light and samples only background pixels, so no halo leaks around the subject. Focus plane: dentist, laptop and dental unit. The door and wall go soft. |
| White and soft blue, natural daylight | The green cast on the walls is neutralised and exposure goes up 0.72 stop with a soft highlight shoulder. Whites lean slightly cool, shadows soft blue, blacks are lifted. Skin is protected from the cool shift, the warm door is pulled back, and highlights get a gentle bloom. |
| Premium commercial | 24 fps with two-frame blending, which gives natural motion blur from the 60p source. Light edge-preserving skin cleanup, luma sharpening only in the in-focus area, subtle vignette and fine grain. |
| 4K vertical 9:16 | 2160x3840 H.264 High, BT.709, -14 LUFS dialogue. Detail is upscaled from 1080p, so this is not native 4K detail. |

## Build

```bash
tools/build_cinematic.sh path/to/IMG_2606.MOV projects/clinic-cinematic/shot.json output/clinic_cinematic_4k.mp4
```

- On first run the script downloads the depth model to `models/` (about 100 MB, ignored by git).
- It writes `output/clinic_cinematic_4k.mp4` and a 1080x1920 `output/clinic_cinematic_phone.mp4`.

## Tuning

All parameters live in `shot.json`:

- **Dolly:** `dolly.scale_*_end` sets the push-in strength and the gap between the two values sets the parallax. `dolly.anchor` is the point the camera moves toward.
- **Depth of field:** `depth_of_field.max_blur_px` sets how much the background blurs, and `sharp_from` / `blur_full_at` set where the focus falloff starts and ends.
- **Grade:** `grade.exposure_stops` and `grade.wb_gains` control brightness and white balance; `shadow_tint` and `highlight_tint` set the blue.

Quick stills without rendering the whole clip:

```bash
python3 tools/cinematic_dolly.py SRC.MOV projects/clinic-cinematic/shot.json --preview 0.5,4,9.5
```
