# Exploded View App — PRD

Nov 25, 2026 · @vikrum

## Overview

Upload a photo of a real object to a desktop website and get an interactive 3D exploded view of that exact object: rotate it, zoom in, and slide it between assembled and exploded.

The guiding idea from the kickoff conversation is that the result shows *your* object, not a catalog model. Your glasses appear with their wear, their particular screws, and the lens that is missing. Vikrum and Tara agreed this is more fun than a generic version.

Status: interview complete. Everything below is agreed unless it sits under Open questions, which the first spike answers.

## Users and platform

v1 is a personal project for two users, Vikrum and Tara, running as a desktop website on Vikrum's Mac.

- **Users.** Just the two of them, sharing one machine. No sign-up, no payments, no public access.
- **Platform.** A desktop website opened in a browser on the same Mac that runs the models (localhost). It does not need to work on phones.
- **Hardware.** An Apple M5 Mac with 128 GB of memory runs the web server and the 3D models.
- **Library.** One shared library stored on that Mac, with no login.

## Core user flow

Six steps take the user from a photo to a saved exploded view.

1. **Upload.** Drag a photo onto the page or choose a file. One photo is enough; a few extra angles are optional. Where the photo came from does not matter.
2. **Isolate.** The app highlights its best guess at the main object. If it guessed wrong, the user clicks the right object.
3. **Identify.** The app shows a short list of what it thinks the object is. The user picks one or types the name. The name is only a hint for naming parts.
4. **Generate.** The app builds a 3D mesh of the object and splits it into parts, showing progress step by step. The wait is up to about 5 minutes.
5. **Explore.** The user rotates, zooms, drags the explode slider, and clicks a part to see its name.
6. **Save or discard.** The user keeps the view in the library or throws it away. Saved views can be renamed.

## Requirements

Each row is an agreed v1 requirement.

| Area | v1 requirement |
| --- | --- |
| Upload | Drag-and-drop or file picker on a desktop page. One photo required; extra angles optional, if the mesh model can use them (see Open questions). |
| Isolation | Automatic cut-out of the most prominent object, shown as a highlight over the photo. Clicking a different object switches the target. |
| Identification | A short list of candidate names for the object, from the Claude API. The user picks one or types their own. |
| Mesh | A 3D mesh of the exact photographed object, wear and missing pieces included. Sides the camera did not see are a plausible guess. |
| Part splitting | The mesh is split into separate parts, delivered as one GLB file with a named node per part. |
| Part naming | Each part gets a short name from the Claude API, using the chosen object name as a hint. |
| Progress | Every pipeline step reports its status. Target: 5 minutes or less from upload to view. |
| Viewer | Rotate, zoom, an explode slider from assembled to fully exploded, and click a part to highlight it and show its name. |
| Save or discard | Every result is shown, however rough. The user chooses to save it or discard it. |
| Library | A grid of saved views with thumbnail and name. Views are auto-named from the object and can be renamed. Saved views are permanent. |
| Subjects | Objects only. A photo of a person or pet gets a polite message instead of a view. |

**Resolved: exact object, name as hint.** v1 always explodes the photographed object. The name the user picks or types is only a hint that helps the app guess the object's parts. There is no separate mode that fetches a generic version by name.

## Non-goals for v1

Everything in this section is deliberately out of v1. Each item follows from an answer given in the interview.

**Product cuts**

- Anything for phones. No mobile layout, no in-browser camera capture, no native app.
- Things inside things. The user cannot click a part and explode it further.
- A generic catalog version of the object fetched by name.
- Engineering accuracy. The view is for curiosity and fun, not for repair, reassembly, or ordering parts.
- Living subjects. People and pets are turned away.
- Accounts, sync, and access from outside the Mac.
- Deleting saved views.
- Downloading the 3D file.
- Sharing a view by link, and any social features.
- Renaming, merging, or otherwise fixing individual parts.
- Augmented reality.

**Technical cuts**

- Gaussian splats. Parts are meshes. A splat for the assembled look is a possible later upgrade.
- Hosted 3D services. Mesh generation and part splitting run on the Mac. The Claude API, used for naming, is the one outside service.
- Invented internal parts in milestone 1. They arrive in milestone 2.
- Full 3D scanning: video capture, LiDAR, or guided walk-around shoots.
- Automatic quality scoring. The user judges each result.

## Technical approach

Everything runs on the Mac except object identification and part naming, which call the Claude API. Part splitting is the one step with no proven route yet.

| Step | What it does | Runs on | How | Confidence |
| --- | --- | --- | --- | --- |
| Isolate | Cuts the target object out of the photo | Mac | Background removal for the automatic guess; a click-prompted segmenter such as SAM for corrections | High |
| Identify | Suggests names for the object | Claude API | The cut-out image is sent with a request for a few candidate names | High |
| Mesh | Turns the cut-out into one textured 3D mesh | Mac | Microsoft TRELLIS.2-4B through the [trellis-mac](https://github.com/shivampkumar/trellis-mac) port, wrapped in a local API that keeps the model loaded | High |
| Split | Separates the mesh into parts | Mac | A ladder: first try porting a part generator ([PartCrafter](https://arxiv.org/html/2506.05573v1) or [Hunyuan3D-Part](https://huggingface.co/tencent/Hunyuan3D-Part)) to the Mac; if that fails, cut the mesh using SAM on rendered views | Unproven |
| Name | Labels each part | Claude API | Each part is rendered and sent with the object name as a hint | Medium |
| View | Shows the interactive exploded view | Browser | A WebGL viewer (three.js proposed); the slider moves each part outward from the object's centre | High |
| Store | Keeps saved views | Mac | The GLB file, the photo, and the names on local disk | High |

**What is known about the mesh step.** trellis-mac takes one image and returns one fused GLB mesh with textures. Its author reports about 3 minutes 20 seconds of generation on an M4 Pro, plus about 100 seconds to load the model, and a memory peak near 18 GB. It is a command-line tool, so the project wraps it in an endpoint. It does no part splitting.

**Risks**

- Part splitting. No Mac port of a part generator was found. The fallback cut leaves open faces, so parts look hollow where they met.
- Time. Mesh generation alone took over 3 minutes on an M4 Pro. The M5 is unmeasured, and splitting and naming add to it.
- Glasses are hard geometry: thin frames, clear lenses, tiny screws. trellis-mac also notes that output meshes can have small holes.
- Licences. Two models that trellis-mac downloads carry restrictions: one is non-commercial only, one is gated behind an access request. Fine for a personal project; a blocker for any public launch.
- Privacy. The photo and part renders leave the Mac when they go to the Claude API.

## Milestones and success criteria

Milestone 1 is done when one convincing end-to-end run works on Vikrum's glasses. No dates are set.

| Milestone | Scope | Done when |
| --- | --- | --- |
| 0. Spike | trellis-mac running behind a local API. Both part-splitting routes tried on photos of glasses. The full pipeline timed on the M5. | A splitting route is chosen and the Open questions below are answered |
| 1. Glasses demo | The full flow for open objects, where every part is visible: upload, isolate, identify, generate, explore, save | A photo of the glasses yields recognizable, named parts (frame, lenses, temples) that explode cleanly, and the view is saved to the library |
| 2. Enclosed objects | Plausible, AI-invented internal parts for objects such as a Rubik's cube | To be defined after milestone 1 |

## Open questions

The product decisions are settled. These remaining questions are technical, and the spike answers them.

- [ ] Which part-splitting route works on the Mac: a ported part generator, or the SAM cut?
- [ ] How long does the whole pipeline take on the M5, and does it fit in 5 minutes?
- [ ] Can the mesh step use extra photos? If not, optional extra angles drop out of milestone 1.
- [ ] Do thin frames, clear lenses, and tiny screws survive mesh generation well enough to split?
- [ ] How many parts should a view aim for, and how small a part is worth separating?
- [ ] How will milestone 2 invent internal parts? Deferred until milestone 1 is done.

## Sources

- [trellis-mac](https://github.com/shivampkumar/trellis-mac): TRELLIS.2 on Apple Silicon, timings and limits
- [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/trellis.2-4b): the mesh model
- [tencent/Hunyuan3D-Part](https://huggingface.co/tencent/Hunyuan3D-Part): mesh segmentation and part generation
- [PartCrafter](https://arxiv.org/html/2506.05573v1): part meshes from a single image
- Kickoff conversation between Vikrum and Tara, November 25, 2026
