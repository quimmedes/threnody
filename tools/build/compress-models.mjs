#!/usr/bin/env node
// Post-build step: lossless meshopt compression of the shipped GLBs (EXT_meshopt_compression, no quantization and no
// filters, so vertex data decode bit-exact; three's GLTFLoader decodes via MeshoptDecoder in src/core/Assets.js).
// Vertices are reordered for the vertex cache / fetch first. Sources in public/ stay untouched: run on dist/.
//   node tools/build/compress-models.mjs dist/assets/models
import { readdir, stat } from 'node:fs/promises';
import { join } from 'node:path';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { reorder } from '@gltf-transform/functions';
import { MeshoptEncoder, MeshoptDecoder } from 'meshoptimizer';

const dir = process.argv[2] || 'dist/assets/models';
await MeshoptEncoder.ready; await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS)
  .registerDependencies({ 'meshopt.encoder': MeshoptEncoder, 'meshopt.decoder': MeshoptDecoder });
let before = 0, after = 0;
for (const f of (await readdir(dir)).filter((n) => n.endsWith('.glb') && !n.startsWith('_'))) {
  const p = join(dir, f);
  const s0 = (await stat(p)).size;
  const doc = await io.read(p);
  if (doc.getRoot().listExtensionsUsed().some((e) => e.extensionName === 'EXT_meshopt_compression')) { console.log(`${f}: already compressed`); continue; }
  doc.setLogger({ debug() {}, info() {}, warn: console.warn, error: console.error });
  await doc.transform(reorder({ encoder: MeshoptEncoder, target: 'size' }));
  doc.createExtension(EXTMeshoptCompression).setRequired(true)
    .setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.QUANTIZE });
  await io.write(p, doc);
  const s1 = (await stat(p)).size;
  before += s0; after += s1;
  console.log(`${f}: ${(s0 / 1e6).toFixed(1)} MB -> ${(s1 / 1e6).toFixed(1)} MB`);
}
console.log(`models: ${(before / 1e6).toFixed(1)} MB -> ${(after / 1e6).toFixed(1)} MB`);
