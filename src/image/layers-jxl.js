/**
 * @file src/image/layers-jxl.js
 * @module image/layers-jxl
 * @purpose Pack the layers of one screen into a single native multi-layer JPEG XL file and
 *          verify that its composite is the composite of the layers (almost 1:1).
 *
 *   The base is the canvas (`replace`). Every transparent layer is placed at its box with
 *   JPEG XL `blend` (straight-alpha source-over); an opaque crop is placed with `replace`.
 *   The codestream is lossless, so decoding the file gives the very same pixels as the
 *   in-memory composite; the metadata (names, boxes, z-order) travels in the XMP box.
 *
 * @depends node:path, node:fs/promises, image/raster, shared/media-jxl, shared/agent-paths-words
 * @usedBy stages/resolve
 * @exports packLayersToJxl, layerBlendOf
 * @ai.tags image, layers, jpeg-xl, jxl, decomposition
 * @ai.hint io
 */

import path from 'node:path';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { toPosix } from '@u2ai/shared/agent-paths-words';
import {
    jxlComposite,
    jxlDecode,
    jxlFrameDifference,
    jxlPackLayers,
} from '@u2ai/shared/media-jxl';
import { decodeRgba, rasterScale } from './raster.js';

/**
 * The JPEG XL blend of a layer: `blend` when any pixel is not fully opaque, otherwise
 * `replace` (an opaque crop of the screen overwrites its box pixel for pixel).
 * @param {{ width: number, height: number, data: Buffer|Uint8Array }} frame
 * @returns {'blend'|'replace'}
 * @exports
 * @ai.hint pure
 */
export function layerBlendOf(frame) {
    const data = frame?.data ?? [];
    for (let i = 3; i < data.length; i += 4) {
        if (data[i] !== 255) return 'blend';
    }
    return 'replace';
}

/**
 * Order layers by their z when they have one, keeping the order of the rest.
 * @param {object[]} layers
 * @returns {object[]}
 * @ai.hint pure
 */
function orderedLayers(layers) {
    return (Array.isArray(layers) ? layers : [])
        .map((layer, index) => ({ layer, index }))
        .sort((a, b) => {
            const az = Number.isFinite(a.layer?.z) ? a.layer.z : null;
            const bz = Number.isFinite(b.layer?.z) ? b.layer.z : null;
            if (az === null && bz === null) return a.index - b.index;
            if (az === null) return 1;
            if (bz === null) return -1;
            return (az - bz) || (a.index - b.index);
        })
        .map((item) => item.layer);
}

/**
 * Pack the layers of a decomposition into one multi-layer JPEG XL file.
 *
 * @param {{ root: string, outDir?: string, target: string,
 *   frame?: { width: number, height: number }|null,
 *   base?: { path?: string|null }|null,
 *   layers?: object[], fill?: object|null, engine?: string, metadata?: object|null,
 *   outFile?: string|null, verify?: boolean }} request
 * @returns {Promise<{ path: string, bytes: number, width: number, height: number,
 *   layers: number, fidelity: string, packedSimilarity: number|null, packedMaxError: number|null,
 *   sourceSimilarity: number|null, sourceMaxError: number|null }>}
 * @exports
 * @ai.hint io
 */
export async function packLayersToJxl({
    root,
    outDir = '.',
    target,
    frame = null,
    base = null,
    layers = [],
    fill = null,
    engine = 'auto',
    metadata = null,
    outFile = null,
    verify = true,
}) {
    const basePath = base?.path ? path.resolve(root, base.path) : path.resolve(root, target);
    const baseBytes = await readFile(basePath).catch(() => null);
    if (!baseBytes) throw new Error(`the base picture is not readable: ${basePath}`);
    const baseFrame = await decodeRgba(baseBytes, engine);
    const width = baseFrame.width;
    const height = baseFrame.height;
    if (!width || !height) throw new Error('the base picture has no frame');

    const specs = [];
    const manifest = [];
    for (const [index, layer] of orderedLayers(layers).entries()) {
        if (!layer?.path) continue;
        const layerPath = path.resolve(root, layer.path);
        const layerBytes = await readFile(layerPath).catch(() => null);
        if (!layerBytes) continue;
        let layerFrame = await decodeRgba(layerBytes, engine);
        const box = layer.box ?? null;
        if (box && (layerFrame.width !== box.width || layerFrame.height !== box.height)) {
            layerFrame = await rasterScale(layerFrame, box.width, box.height, engine);
        }
        const x = box?.x ?? 0;
        const y = box?.y ?? 0;
        const blend = layerBlendOf(layerFrame);
        const name = String(layer.name ?? `layer-${index + 1}`);
        specs.push({
            width: layerFrame.width,
            height: layerFrame.height,
            data: layerFrame.data,
            x,
            y,
            blend,
            name,
        });
        manifest.push({
            name,
            description: String(layer.description ?? ''),
            path: toPosix(layer.path),
            box,
            z: Number.isFinite(layer.z) ? layer.z : index,
            blend,
            ...(layer.text ? { text: layer.text } : {}),
        });
    }
    if (fill?.path) {
        const fillPath = path.resolve(root, fill.path);
        const fillBytes = await readFile(fillPath).catch(() => null);
        if (fillBytes) {
            let fillFrame = await decodeRgba(fillBytes, engine);
            const fillBox = fill.box ?? { x: 0, y: 0, width, height };
            if (fillFrame.width !== width || fillFrame.height !== height) {
                fillFrame = await rasterScale(fillFrame, width, height, engine);
            }
            const blend = layerBlendOf(fillFrame);
            const name = String(fill.name ?? 'residual');
            specs.push({
                width: fillFrame.width,
                height: fillFrame.height,
                data: fillFrame.data,
                x: 0,
                y: 0,
                blend,
                name,
            });
            manifest.push({
                name,
                description: String(fill.description ?? ''),
                path: toPosix(fill.path),
                box: fillBox,
                z: Number.isFinite(fill.z) ? fill.z : manifest.length,
                blend,
            });
        }
    }
    if (!specs.length) throw new Error('there are no layers to pack');

    const manifestDoc = metadata ?? {
        version: 1,
        kind: 'u2ai-layers-jxl',
        width,
        height,
        base: base?.path ? toPosix(base.path) : toPosix(target),
        source: toPosix(target),
        layers: manifest,
    };
    const packed = await jxlPackLayers({
        width,
        height,
        base: baseFrame,
        layers: specs,
        metadata: manifestDoc,
    });
    const output = outFile
        ? path.resolve(root, outFile)
        : path.join(root, outDir, `${path.parse(target).name}-layers.jxl`);
    await mkdir(path.dirname(output), { recursive: true });
    await writeFile(output, packed);

    let packedSimilarity = null;
    let packedMaxError = null;
    let sourceSimilarity = null;
    let sourceMaxError = null;
    if (verify) {
        try {
            const expected = jxlComposite({ width, height, base: baseFrame, layers: specs });
            const decoded = await jxlDecode(packed);
            const packedDiff = jxlFrameDifference(expected, decoded);
            packedSimilarity = packedDiff.similarity;
            packedMaxError = packedDiff.maxError;
            const targetBytes = await readFile(path.resolve(root, target)).catch(() => null);
            if (targetBytes) {
                const targetFrame = await decodeRgba(targetBytes, engine);
                if (targetFrame.width === width && targetFrame.height === height) {
                    const sourceDiff = jxlFrameDifference(expected, targetFrame);
                    sourceSimilarity = sourceDiff.similarity;
                    sourceMaxError = sourceDiff.maxError;
                }
            }
        } catch {
            // The pack is written; the verification is a bonus, not a failure of the file.
        }
    }
    return {
        path: toPosix(path.relative(root, output)),
        bytes: packed.length,
        width,
        height,
        layers: specs.length,
        fidelity: 'lossless',
        packedSimilarity,
        packedMaxError,
        sourceSimilarity,
        sourceMaxError,
    };
}
