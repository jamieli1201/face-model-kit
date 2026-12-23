# Face model kit

Turns a folder of photos of one person into a bald, textured head in a lit Blender scene, and explains how to take it from there to a finished likeness.

- `SKILL.md`: the process. Start here.
- `WORKBOOK.md`: what worked and what did not across six builds.
- `setup.sh`: installs what the scripts need.
- `1_photos.py`, `2_shape.py`, `3_look.py`, `4_skin.py`, `5_scene.py`: the steps, in order.
- `likeness.py`: compares versions of one person.
- `examples/`: code to read and adapt. It does not run on its own.

Eyelids, ears, brow hairs, glasses and hair are still made by hand for each person.

## Privacy

This repository holds no photos, renders or face data. Keep it that way: `.gitignore` blocks images, `.blend` files and solved face data. Keep your work folder outside the repository.

## Licences of the parts it downloads

The InsightFace likeness model is for non-commercial use. ICT-FaceKit and the face-parsing code are MIT.
