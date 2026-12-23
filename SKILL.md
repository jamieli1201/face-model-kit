---
name: face-model-workbook
description: Step-by-step process for building a Blender head that looks like a real person from photos, distilled from six ranked builds. Use for any new face model.
---

# Face model workbook

How to turn a folder of photos into a Blender head that people recognise. It comes from six finished builds, ranked by the person who ordered them. Rules are weighted by that ranking: what the top two did counts most, above all the second, because its result was repeatable.

Evidence labels: **[strong]** seen in several builds or in the second-ranked one, **[once]** seen in one build, **[idea]** not proven.

## The seven rules that decide the result

1. **Use every good photo for shape and skin. Never copy one "hero" photo.** [strong] All five later builds tried copying one photo, looked wrong, and undid it. No photo should carry more than about 10% (with few photos, 15%). If asked to copy one photo, say this and offer it as a side-by-side test.
2. **Show grey heads before any skin or hair, and let the person pick.** [strong] Twice the favourite was an early test picture that later work had moved away from.
3. **Freeze what they approve.** [strong] Save a numbered copy. After approval, change only the named part and prove nothing else moved. Both top builds did this. The weaker ones kept re-solving the whole face.
4. **Points lining up is not likeness.** [strong] Faces with eyes, nose and mouth within 1% still looked like strangers. The step that fixed four builds was making every visible skin pixel and the face outline agree across all photos.
5. **Keep the flaws.** [strong] Uneven lids, crooked mouth, moles, marks, stubble. Smoothing, mirroring and evening out made every face generic, and cost 0.07 to 0.13 in the likeness score.
6. **A relaxed, living expression.** [strong] Average several calm photos of this person, keep left and right different, lips barely parted or closed as in their photos, and at most a hint of a smile (the favourite used 0.15). Never wide eyes, a blank stare or a perfectly level face.
7. **The person's eye is the judge. The score is only a smoke alarm.** [strong] Across people the score did not follow the ranking at all: the favourite had the lowest score (0.42) and the fourth-ranked the highest (0.75). Use it only to compare versions of one person with the same camera, light and hair. Under 0.02 is noise.

## Before starting: ask once, in one message

- 10 to 20 photos: front, both three-quarter sides, at least one true side view, one of the hair from the side or back, some with a calm face, some in soft daylight. A sharp, straight, unedited ID-style photo helps a lot.
- Which 3 look most like them? What does this person look like now (hairstyle, hair colour, beard)?
- What makes friends recognise them instantly: glasses, earring, hair, moles, a way of smiling?
- Any mirrored selfies, beauty filters, or old photos?
- What is it for, and is the person happy to have it made?

Do not wait for answers to begin sorting. If the photos are thin, say that more photos will help more than any tool.

## The process

Commands are for the scripts in this repository. If they are not available, ask for them once. Without them, follow the same steps and write the tools: MediaPipe face points, a face-parsing mask, the ICT-FaceKit base head, InsightFace for the score.

```
bash setup.sh ~/facekit                         # once per machine, about a minute
export FACEKIT=~/facekit FACEWORK=~/work/person  # one folder per person, outside temp folders
PY=~/facekit/v/bin/python
```

**1. Sort the photos** (under a minute). `$PY 1_photos.py PHOTO_DIR`, then look at `sheet_photos.jpg` and edit `photos.json`.
- Check it found the right person in group photos, and that the coloured masks sit on skin, hair and glasses.
- Lower or drop: lying down (the jaw spreads), pouting, tiny, blurry, filtered. Near-identical shots share one photo's weight.
- Find mirrored selfies by moles and hair parting; set `mirrored` and run again.
- Set `rest` only on calm faces that look like them. Keep 2 good photos as `hold_out` if there are more than 12.

**2. Solve the shape** (about 2 minutes). Make three: `$PY 2_shape.py --stiff 0.04 --out s04`, then `0.02`, `0.01`.
- `--stiff` matters most. Too high is bland, too low is lumpy (0.006 was visibly lumpy).
- Any photo it lists as not lined up gets checked, fixed or dropped.

**3. Look, then STOP AND SHOW.** `$PY 3_look.py lineup s04 s02 s01`, then `overlay` and `wrap` on the best.
- Overlay: does the green outline follow the jaw, are lids and nose wings on the lines?
- Wrap puts one photo's real skin on the shape and turns it. Wrong here means the shape is wrong. Right here means the shape is fine: **leave it alone**, later trouble is skin, light, eyes or hair.
- Show the lineup with neutral letters. Ask "which one is them, and what is off?" Save the chosen one as approved.

**4. First skin and scene, then STOP AND SHOW.** `$PY 4_skin.py s02`, then `python3 5_scene.py person_v1.blend` (add `--draft` for a quick look, `--photo NAME` to render through a photo's own camera).
- This gives a bald, textured head in a soft-lit scene. It should already be recognisable. If it is not, do not hide it under hair.
- From here camera, light, exposure and samples are fixed for the whole job.

**5. Eyes.** They carry most of the "alive" feeling.
- Trace both lids in 3 or 4 sharp open-eye photos and find them in 3D. Do not guess from one photo; ID photos often have wider eyes than usual.
- The upper lid covers the top of the iris. Dark brown iris, not pure black. Whites off-white and shaded at the top. Add the lash line, crease, pink inner corner and wet lower edge.
- If the look is wrong, nudge the lids a few percent. Do not move or re-aim the eyeballs: that broke the favourite once.

**6. Finish the skin.** Retouch only what is provably not skin: glasses leftovers, hair strands, collar edges, coloured light. Keep the shading beside the nose. Then add pores, faint hairs, stubble and lip creases on top. Do brows as real hairs over the photo colour, following each brow separately. Refit ears as a whole and do not mirror them.

**7. Signature features.** Glasses, earring, piercings and moles are separate, accurate objects. Get their size and position from several photos. They do a large share of instant recognition.

**8. Hair, in this order: outline, colour, locks, strays.** The most common reason the weaker builds looked wrong.
- Pick ONE real everyday hairstyle and colour with the person. Do not mix photos of different cuts.
- Match the outer outline and fringe line against several photos before growing strands.
- Take colour from daylight photos. Dark roots, slightly lighter tips, small variation between strands. One uniform bright colour looks like a cap.
- Strands gather into locks of different sizes with gaps and a few strays. Soft, uneven edges at fringe, sideburns and nape.
- Hair must cast shadow on the forehead. Avoid bowl, helmet and spiky-fringe shapes.

**9. Compare, then STOP AND SHOW.** Put the render beside 3 or 4 real photos at the same size: `$PY 3_look.py sheet out.jpg a.png b.png`. Look for the single worst thing, fix only that, repeat.
- `$PY likeness.py score v1.png v2.png` compares versions. `swap` shows which area gains most from the real photo.
- Change one thing per test. A round that bundles changes teaches nothing.
- When fixes stop being visible side by side, stop and offer a choice.

**10. Hand over.** Pack the textures, save, reopen the saved file, render it once more, and look at that render. Send the .blend, front and two side renders, the photo comparison, the honest score, and what is still guessed (often the back of the hair and hidden skin). Tell them if the file is over 32 MB so they download it.

## Settings that worked

| Thing | Start with | From |
|---|---|---|
| Camera | Level with the face, 0.8 to 1.1 m, 78 to 105 mm lens | Top build 0.86 m, 78 mm |
| Light | Very large soft key at the front side, weak fill, faint rim, grey world | Soft light won the tests in three builds. `--light top1` is the favourite's own light |
| Render | Cycles, 128 samples, 1200 x 1500, AgX Medium High Contrast | Top build |
| Skin | Subsurface 0.22, scale 0.0045, radius 1 / 0.32 / 0.16, specular 0.42 | Top build |
| Skin texture | 3072 px or more, colour, roughness and bump, plus fine noise bump | Top build |
| Hair | 50,000 to 100,000 strands, roughness 0.22 to 0.3, melanin 0.99 for black hair | Builds 1, 4, 5 |
| Brows | about 1,300 hairs | Top build |
| Eyes | Clear wet coat 1.0, roughness 0.015, separate tear line | Top build |

## When it looks wrong

| They say | Look at first | Usually not |
|---|---|---|
| "Not them at all" | Shape, then whether one photo dominated | Skin detail |
| "Looks weird" / uncanny | Stare, too even, too smooth, frozen mouth | Score |
| "Looks younger" | Skin too smooth, eyes too large, chin short, tidy fringe | Overall size |
| "Slop" | Hair cap, wrong hair colour, averaged expression | More polish on the face |
| "Close, but off" | Lids, brow height and thickness, nose wing width, mouth corners | A new whole-face solve |
| "The old one was better" | Go back to that file and re-apply only what they liked | Arguing with the score |

## Traps

- Group photos: score and points can lock onto the wrong face. Check the sheet.
- Do not pipe a build script into `head`; it can stop before saving.
- Check that a comparison sheet shows the new render, not an old file.
- Skin steps can use several GB. Run one at a time.
- Keep scripts and approved .blend files in permanent storage, with version numbers.
- Do not send a version that you know is worse. If you do want a choice, say which is which.
- Photos of friends stay private. Do not publish them or send them to online services without a clear yes. The likeness model is for non-commercial use.

## Tools worth a test, not yet tried in these builds

Search for news first; this moves fast. Try one only as a grey-head option in step 3, beside the kit's own heads. [idea]
- Google GNM Head: free head model that now includes a step predicting head shape from a photo, runs locally, https://github.com/google/GNM. Best first candidate: its shared-shape fitting is described for video, not loose photos, so combine its per-photo heads yourself
- KeenTools FaceBuilder: paid Blender add-on that fits a head to several photos by hand-placed pins, https://keentools.io

## Reply style for this work

Lead with the picture. Say in plain words what changed, what is still wrong, and ask one question. State the score only next to the previous version's score.
