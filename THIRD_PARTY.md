# Third-party material

The code in this repository is under the Apache License 2.0
([`LICENSE`](LICENSE)). The files below came from elsewhere and keep their own
licenses. The benchmark data on Hugging Face lists its third-party assets in
its dataset card.

## Gesture poses from Microsoft Rocketbox

- Files: `ludius/src/ludius/simulator/render/gesture_poses/mit_manual_capture/*.json`
  (38 files).
- Source: animation clips of the Microsoft Rocketbox library,
  <https://github.com/microsoft/Microsoft-Rocketbox>, folder
  `Assets/Animations/all_animations_max_motextr_static/`.
- Changes: each file keeps one frame of one clip, its upper-body bone
  rotations retargeted onto the avatar skeleton, and names its source clip and
  frame.
- License: MIT.

```text
MIT License

Copyright (c) 2020 Microsoft

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Empathic communication framework

- File: `ludius/catalogues/evaluation/emo-support-v1.json`, field `framework`.
- Source: Appendix I (pages 35 to 39) of Aakriti Kumar, Nalin Poungpeth, Diyi
  Yang, Erina Farrell, Bruce Lambert and Matthew Groh, "When Large Language
  Models are Reliable for Judging Empathic Communication", arXiv:2506.10150v2,
  <https://arxiv.org/abs/2506.10150v2>.
- License: CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>.
- Changes: the protocol around the text, with one dimension (emotional
  support) and its scale, adapts the paper's method and is not an exact
  reproduction of it (`ludius/catalogues/evaluation/README.md`).

The protocol also records the authors' repository,
<https://github.com/aakriti1kumar/replication-data-and-code-when-LLMs-reliable-empathic-communication>,
at revision `713458108e28897fccf136a6337296b5199cb617`, under MIT:

```text
MIT License

Copyright (c) 2025 Aakriti Kumar

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Example responses in the emotional-support protocol

- File: `ludius/catalogues/evaluation/emo-support-v1.json`, the three
  `examples` of the `emotional_support` dimension.
- Source: field `Human.response` of the dataset of Yidan Yin, Nan Jia and
  Cheryl J. Wakslak, "AI can help people feel heard, but an AI label
  diminishes this impact", <https://doi.org/10.1073/pnas.2319112121>; data
  file <https://osf.io/download/q458u/>.
- License: none declared on the OSF project, so no license is granted for
  these three responses and the repository's Apache-2.0 license does not
  cover them. They are included with this attribution only; rights remain
  with their authors.

## Not included: Blender as a Python module (`bpy`)

- `ludius` depends on `bpy` (`ludius/pyproject.toml`), Blender packaged as a
  Python module, <https://www.blender.org>. It is installed from PyPI,
  <https://pypi.org/project/bpy/>, and is not part of this repository.
- License: GPL-3.0, as PyPI lists it for the pinned version.
- This repository ships source only. Distributing Ludius together with
  `bpy`, for example as a built Docker image, has to follow the GPL-3.0's
  terms.
