# Third-party notices

## Next.js starter materials

The frontend includes starter material from Vercel’s create-next-app. The five bundled vectors are `file.svg`, `globe.svg`, `next.svg`, `vercel.svg` and `window.svg`. This upstream version contains the same five files. The MIT notice accompanying the starter is reproduced below. [Bundled assets](../Project/frontend_app/public) · [Upstream starter assets](https://github.com/vercel/next.js/tree/v15.3.1/packages/create-next-app/templates/app/ts/public) · [Upstream license](https://github.com/vercel/next.js/blob/v15.3.1/license.md)

```text
The MIT License (MIT)

Copyright (c) 2025 Vercel, Inc.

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

## Installed dependencies and model assets

The Python requirements and npm lockfile identify the packages used when installing the app. License identifiers and integrity hashes are preserved in the npm lockfile. Each installed package carries its own upstream terms. The frontend also requests Geist fonts through Next.js, and the backend obtains the BGE ONNX model and tokenizer on first use if they are missing from the cache. Review the accompanying terms if you later bundle installed packages, fonts or model assets. [Python requirements](../Project/requirements.txt) · [Frontend lockfile](../Project/frontend_app/package-lock.json) · [Font imports](../Project/frontend_app/src/app/layout.tsx) · [Model loader](../Project/core/models.py)
