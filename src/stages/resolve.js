/**
 * @file src/stages/resolve.js
 * @module stages/resolve
 * @purpose Stage 5: assemble the final decomposition.json out of everything the earlier stages
 *          produced, and — in advanced mode — split one screen into layers.
 *
 *   The stages form a chain. The decompose stage cuts the screens, rectify may project them,
 *   reconstruct may repair a fragment of one, overlap may clean a foreign region out of one.
 *   Each stage writes a new file and remembers what it replaced, so the final answer is not the
 *   first file but the last one in the chain — and the file it points at has to exist, because a
 *   decomposition that names a picture nobody can open is not a decomposition.
 *
 *   The layer split is the advanced part, and it has four routes:
 *     - `seedream`: the model of the layer route (seedream-5.5) splits the screen itself and answers
 *       with a base picture and transparent PNG layers, each with a bounding box in the coordinates
 *       of the base. The file of a layer is scaled on its own by the model, so it is brought to
 *       `w × h` of its box before it is written — the pixels of the file are not the coordinates of
 *       the base. The route is a route of its own: the host that serves that model is not the host
 *       that repairs a picture, and its key is its own (`APIMART_API_KEY` by default);
 *     - `nano-banana`: Gemini Nano Banana 3 splits the screen itself and answers with an opaque
 *       background first and transparent PNG layers aligned to the same canvas (no bounding boxes);
 *     - `gpt-image`: the future gpt-image-3 family (`gpt-image-3`, `gpt-image-3.0`) may split the
 *       screen itself through the same `layer_decomposition` mode: a base first, then full-canvas
 *       or boxed transparent layers;
 *     - `nano-banana` in the SVG format (`stages.resolve.layerFormat: 'svg'`): Gemini Nano Banana 3
 *       creates an editable multi-layer SVG document (its native `task: "svg"` / Ext
 *       `svg_layering` mode). The document is saved whole and every top-level layer group is cut
 *       into an SVG file of its own;
 *     - `director`: the text role names the layers with a box and the harness cuts those boxes out
 *       of the pixels of the screen.
 *
 *   The model never draws a layer in the second case: it only says where it is, and the pixels of
 *   the layer are the pixels of the screen.
 *
 * @depends node:path, node:fs/promises, agent/schemas, agent/paths, agent/tool-specs,
 *   image/raster, image/sizing, openai/images, openai/responses, openai/seedream, roles/index
 * @usedBy shared/pipeline
 * @exports runResolve, LAYERS_DIR, LAYER_RESPONSE_FILE, DECOMPOSITION_FILE, DIRECTOR_TOOLS,
 *   resolveLayerSource, resolveLayerModel
 * @ai.tags decomposition, output, layers
 * @ai.hint keep
 */

import path from 'node:path';
import { mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { LAYERS_SCHEMA } from '../agent/schemas.js';
import { ROLE_INSTRUCTIONS } from '../roles/index.js';
import { resolveInside, toPosix } from '@u2ai/shared/agent-paths-words';
import { toolSpecs } from '../agent/tool-specs.js';
import { rasterCrop, rasterFitToBox, rasterInfo, rasterizeSvg, decodeRgba, encodeRgba, rasterScale } from '../image/raster.js';
import { packLayersToJxl } from '../image/layers-jxl.js';
import { isSvgDocument, splitSvgLayers } from '../image/layers-svg.js';
import { downscaleToMaxSide } from '../image/sizing.js';
import { sniffImage } from '../openai/images.js';
import { imagePart } from '@u2ai/shared/openai-responses';
import { writeFileAtomic } from '@u2ai/shared/house';
import {
    SEEDREAM_INPUT_MAX_BYTES, SEEDREAM_INPUT_MAX_PIXELS, SEEDREAM_MODEL, decomposeLayers,
    downloadImageBytes, isSeedream55, parseLayerDecomposition,
} from '../openai/seedream.js';
import {
    NANO_BANANA_INPUT_MAX_BYTES, NANO_BANANA_LAYER_PROMPT, NANO_BANANA_MODEL,
    NANO_BANANA_SVG_PROMPT, decomposeNanoBananaLayers, decomposeNanoBananaSvg,
    isNanoBananaLayer,
} from '../openai/nanobanana.js';
import {
    GPT_IMAGE_LAYER_PROMPT, decomposeGptImageLayers, isGptImage3Layer,
} from '../openai/gptimage.js';

/** Directory of the layer files, next to the decomposition JSON. */
export const LAYERS_DIR = 'layers';

/** The raw JSON answer of the layer request, saved next to the layers. */
export const LAYER_RESPONSE_FILE = 'response.json';

/** The name of the final file. */
export const DECOMPOSITION_FILE = 'decomposition.json';

/** The tools the director may call while it splits a screen into layers. */
export const DIRECTOR_TOOLS = ['view_image'];

/**
 * The wording that asks the image model for tight boxes.
 *
 * The vendor scales every layer on its own, so the box of a layer is the only thing that decides
 * the size of the layer file: a square box around a wide object buys back exactly the padding the
 * split was made to remove. The canvas cannot be asked for (the model scales each layer
 * independently), but the box is a number the model writes, so it can.
 */
const TIGHT_BOX_PROMPT = 'Report each bounding_box as the tightest rectangle that fully contains the visible pixels of that layer, '
    + 'with no margin, no padding and no allowance for shadow. Do not round a box to a square and do not widen or heighten it to a '
    + 'convenient size: a wide element gets a wide box, a tall element a tall box, and each box keeps the aspect ratio of what it frames. '
    + 'Keep every box inside the frame of the source image.';


/**
 * The chain of the files: what replaced what.
 *
 * Every stage that writes a new file remembers the file it replaced, so the chain is a map from a
 * path to the paths that took its place. One source may become several files — a collage is cut
 * one screen at a time — so a path maps to a list, not to a single file. A stage that kept the
 * original maps a path onto itself, which is where the walk stops.
 * @param {object} state pipeline state
 * @returns {Map<string, Array<{ to: string, kind: string, stage: string }>>}
 * @ai.hint pure
 */
export function buildChain(state) {
    const chain = new Map();
    const stages = [
        { stage: 'rectify', list: state?.rectified, kind: 'restored' },
        { stage: 'reconstruct', list: state?.restored, kind: 'repaired' },
        { stage: 'overlap', list: state?.overlapResolved, kind: 'repaired' },
    ];
    for (const { stage, list, kind } of stages) {
        for (const entry of list ?? []) {
            const from = toPosix(entry?.from ?? '');
            const to = toPosix(entry?.to ?? '');
            if (!from || !to || from === to) continue;
            if (!chain.has(from)) chain.set(from, []);
            const produced = chain.get(from);
            if (!produced.some((item) => item.to === to)) produced.push({ to, kind, stage });
        }
    }
    return chain;
}

/**
 * Walk the chain to the files that ended up on the disk.
 *
 * A source that was cut into several screens has several ends, and every branch of the chain is
 * walked to its own end: the screens of a collage are the files of the last stage.
 * @param {string} start the path the screen was born with
 * @param {Map<string, Array<{ to: string, kind: string, stage: string }>>} chain
 * @returns {{ paths: string[], path: string, kind: string|null, steps: string[] }}
 * @ai.hint pure
 */
export function followChain(start, chain) {
    const walk = (current, seen) => {
        const key = toPosix(current ?? '');
        if (!key || seen.has(key)) return [{ path: key, kind: null, steps: [] }];
        const next = chain.get(key);
        if (!next?.length) return [{ path: key, kind: null, steps: [] }];
        const out = [];
        for (const item of next) {
            for (const tail of walk(item.to, new Set([...seen, key]))) {
                out.push({
                    path: tail.path,
                    kind: tail.kind ?? item.kind,
                    steps: [item.stage, ...tail.steps],
                });
            }
        }
        return out;
    };
    const ends = walk(start, new Set());
    const paths = ends.map((end) => end.path).filter(Boolean);
    const steps = ends[0]?.steps ?? [];
    return {
        paths: paths.length ? paths : [toPosix(start ?? '')],
        path: paths[0] ?? toPosix(start ?? ''),
        kind: ends[0]?.kind ?? null,
        steps,
    };
}

/**
 * A file name a person can read: Latin letters, digits and dashes.
 * @param {unknown} name the name the role gave the layer
 * @param {number} index the order of the layer
 * @returns {string}
 * @ai.hint pure
 */
export function layerSlug(name, index) {
    const clean = String(name ?? '')
        .normalize('NFKD')
        .replace(/[^a-z0-9]+/gi, '-')
        .replace(/^-+|-+$/g, '')
        .toLowerCase()
        .slice(0, 32);
    return clean || `layer-${index + 1}`;
}

/**
 * Save the raw answer of the layer request next to the layers.
 *
 * The parser keeps only the fields the harness needs; the answer of the vendor also carries
 * names, descriptions, OCR texts, styles and the other hints that help a person understand
 * where to dig. The file is a small envelope: who answered (route, model, host, taskId), what
 * was asked (target, prompt), and the answer itself under `response`, untouched.
 * @param {{ root: string, layersDir: string, route: string, model?: string|null,
 *   host?: string|null, taskId?: string|null, target: string, prompt?: string|null,
 *   response?: object|null }} options
 * @returns {Promise<{ path: string, route: string, model: string|null, host: string|null,
 *   taskId: string|null, bytes: number }>}
 * @ai.hint io
 */
async function saveLayerResponse({
    root, layersDir, route, model = null, host = null, taskId = null, target, prompt = '', response = null,
}) {
    const file = path.join(layersDir, LAYER_RESPONSE_FILE);
    const document = {
        kind: 'u2ai-layer-decomposition-response',
        route: String(route ?? ''),
        model: model ? String(model) : null,
        host: host ? String(host) : null,
        taskId: taskId ? String(taskId) : null,
        target: toPosix(target ?? ''),
        prompt: String(prompt ?? ''),
        response: response ?? null,
    };
    const text = `${JSON.stringify(document, null, 2)}\n`;
    await writeFileAtomic(file, text);
    return {
        path: toPosix(path.relative(root, file)),
        route: document.route,
        model: document.model,
        host: document.host,
        taskId: document.taskId,
        bytes: Buffer.byteLength(text),
    };
}

/**
 * Repair the gaps a layer split leaves in the composite, without changing its layers.
 *
 * The model sometimes returns a layer with only the text of a block and drops the shape
 * behind it, or the layer cap drops the last layers. The base picture is the canvas under
 * every layer, so the pixels that no kept layer covers and that differ from the source are
 * taken from the source. The pixels that are covered by at least one layer but still differ
 * from the source (the missing shape on top of a sidebar, the model's redraw drift) go into
 * one residual layer over the top, so the composite matches the screen again while the
 * semantic layers stay untouched. The residual is a separate `layerFill` entry and is
 * packed into the JPEG XL together with the layers.
 * @param {{ root: string, layersDir: string, target: string, base: object|null,
 *   baseFrame: { width: number, height: number }, layers: object[], engine: string,
 *   warnings: string[], threshold?: number }} options
 * @returns {Promise<{ base: object|null, fill: object|null }>}
 * @ai.hint io
 */
async function repairSplitGaps({
    root, layersDir, target, base, baseFrame, layers = [], engine = 'auto', warnings = [], threshold = 12,
}) {
    if (!base?.path || !baseFrame?.width || !baseFrame?.height) return { base, fill: null };
    const width = Number(baseFrame.width);
    const height = Number(baseFrame.height);
    const baseFile = path.resolve(root, base.path);
    const baseBytes = await readFile(baseFile).catch(() => null);
    const targetBytes = await readFile(path.resolve(root, target)).catch(() => null);
    if (!baseBytes || !targetBytes) return { base, fill: null };
    const baseFrameImage = await decodeRgba(baseBytes, engine).catch(() => null);
    if (!baseFrameImage || baseFrameImage.width !== width || baseFrameImage.height !== height) {
        return { base, fill: null };
    }
    let source = await decodeRgba(targetBytes, engine).catch(() => null);
    if (!source?.width || !source?.height) return { base, fill: null };
    if (source.width !== width || source.height !== height) {
        source = await rasterScale(source, width, height, engine).catch(() => null);
    }
    if (!source || source.width !== width || source.height !== height) return { base, fill: null };

    const ordered = layers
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

    const covered = new Uint8Array(width * height);
    const composite = Buffer.from(baseFrameImage.data);
    for (const layer of ordered) {
        const box = layer?.box;
        if (!box || !layer?.path) continue;
        const bytes = await readFile(path.resolve(root, layer.path)).catch(() => null);
        if (!bytes) continue;
        let frame = await decodeRgba(bytes, engine).catch(() => null);
        if (!frame?.width || !frame?.height) continue;
        const boxWidth = Math.max(1, Math.ceil(box.width));
        const boxHeight = Math.max(1, Math.ceil(box.height));
        if (frame.width !== boxWidth || frame.height !== boxHeight) {
            frame = await rasterScale(frame, boxWidth, boxHeight, engine).catch(() => null);
            if (!frame) continue;
        }
        const x0 = Math.max(0, Math.floor(box.x));
        const y0 = Math.max(0, Math.floor(box.y));
        const x1 = Math.min(width, x0 + boxWidth);
        const y1 = Math.min(height, y0 + boxHeight);
        for (let y = y0; y < y1; y++) {
            const sy = y - Math.floor(box.y);
            for (let x = x0; x < x1; x++) {
                const sx = x - Math.floor(box.x);
                const si = (sy * frame.width + sx) * 4;
                const alpha = frame.data[si + 3];
                if (!alpha) continue;
                const out = y * width + x;
                covered[out] = 1;
                const di = out * 4;
                if (alpha === 255) {
                    composite[di] = frame.data[si];
                    composite[di + 1] = frame.data[si + 1];
                    composite[di + 2] = frame.data[si + 2];
                } else {
                    const inv = 255 - alpha;
                    composite[di] = Math.round((frame.data[si] * alpha + composite[di] * inv) / 255);
                    composite[di + 1] = Math.round((frame.data[si + 1] * alpha + composite[di + 1] * inv) / 255);
                    composite[di + 2] = Math.round((frame.data[si + 2] * alpha + composite[di + 2] * inv) / 255);
                }
                composite[di + 3] = 255;
            }
        }
    }

    // 1. The uncovered pixels that differ from the source go into the base canvas.
    let baseRepaired = 0;
    for (let index = 0; index < width * height; index++) {
        if (covered[index]) continue;
        const at = index * 4;
        const diff = Math.max(
            Math.abs(baseFrameImage.data[at] - source.data[at]),
            Math.abs(baseFrameImage.data[at + 1] - source.data[at + 1]),
            Math.abs(baseFrameImage.data[at + 2] - source.data[at + 2]),
        );
        if (diff <= 24) continue;
        baseFrameImage.data[at] = source.data[at];
        baseFrameImage.data[at + 1] = source.data[at + 1];
        baseFrameImage.data[at + 2] = source.data[at + 2];
        baseFrameImage.data[at + 3] = source.data[at + 3];
        baseRepaired += 1;
    }
    let nextBase = base;
    if (baseRepaired > 0) {
        const png = await encodeRgba(baseFrameImage, engine);
        await writeFile(baseFile, png);
        nextBase = { ...base, repairedPixels: baseRepaired };
        warnings.push(`resolve: ${baseRepaired} pixel(s) of the base were taken from ${target} where the layer split left no layer`);
    }

    // 2. The remaining mismatches over the layers become the residual layer on top.
    const residual = Buffer.alloc(width * height * 4);
    let fillPixels = 0;
    for (let index = 0; index < width * height; index++) {
        const at = index * 4;
        const diff = Math.max(
            Math.abs(composite[at] - source.data[at]),
            Math.abs(composite[at + 1] - source.data[at + 1]),
            Math.abs(composite[at + 2] - source.data[at + 2]),
        );
        if (diff <= threshold) continue;
        residual[at] = source.data[at];
        residual[at + 1] = source.data[at + 1];
        residual[at + 2] = source.data[at + 2];
        residual[at + 3] = source.data[at + 3];
        fillPixels += 1;
    }
    if (!fillPixels) return { base: nextBase, fill: null };
    const fillName = 'residual';
    const fillFile = path.join(layersDir, `${String(layers.length + 1).padStart(2, '0')}-${fillName}.png`);
    const png = await encodeRgba({ width, height, channels: 4, data: residual }, engine);
    await writeFile(fillFile, png);
    const maxZ = ordered.reduce((top, layer) => Math.max(top, Number.isFinite(layer?.z) ? layer.z : 0), 0);
    const fill = {
        name: fillName,
        description: 'Source pixels where the layers left a gap or differ from the source',
        path: toPosix(path.relative(root, fillFile)),
        screen: target,
        box: { x: 0, y: 0, width, height },
        z: maxZ + 1,
        pixels: fillPixels,
    };
    warnings.push(`resolve: the residual layer keeps ${fillPixels} pixel(s) of ${target} where the layers differ from the source`);
    return { base: nextBase, fill };
}

/**
 * Keep a box inside the frame of the picture.
 * @param {{ x: number, y: number, width: number, height: number }} box
 * @param {{ width: number, height: number }} frame
 * @returns {{ x: number, y: number, width: number, height: number }|null} null when the box is empty
 * @ai.hint pure
 */
export function clampBox(box, frame) {
    if (!frame?.width || !frame?.height) return null;
    const x = Math.max(0, Math.min(Math.floor(box.x), frame.width - 1));
    const y = Math.max(0, Math.min(Math.floor(box.y), frame.height - 1));
    const width = Math.min(Math.ceil(box.width), frame.width - x);
    const height = Math.min(Math.ceil(box.height), frame.height - y);
    if (width < 1 || height < 1) return null;
    return { x, y, width, height };
}

/**
 * The prompt of the Nano Banana 3 layer split: the layers are aligned full-canvas pictures,
 * so there are no bounding boxes to ask for.
 */
const NANO_LAYER_PROMPT = NANO_BANANA_LAYER_PROMPT;

/**
 * The model of the layer route: the one that splits a screen into layers.
 *
 * The layer split has a model of its own — it is not the picture model of the repairs. The
 * config names it (`stages.resolve.layerModel`); without a name the picture model is asked, and
 * without one of those the seedream route is the answer.
 * @param {{ config?: object, imageModel?: string|null }} params
 * @returns {string}
 * @exports
 * @ai.hint pure
 */
export function resolveLayerModel({ config = null, imageModel = null } = {}) {
    const asked = config?.stages?.resolve?.layerModel;
    const format = String(config?.stages?.resolve?.layerFormat ?? 'png').trim().toLowerCase();
    let model = SEEDREAM_MODEL;
    if (typeof asked === 'string' && asked.trim()) model = asked.trim();
    else if (typeof imageModel === 'string' && imageModel.trim()) model = imageModel.trim();
    // The editable multi-layer SVG is a native mode of Nano Banana 3 only: the SVG format
    // always asks the Nano Banana family, keeping an Ext model when one was named.
    if (format === 'svg' && !isNanoBananaLayer(model)) return NANO_BANANA_MODEL;
    return model;
}

/**
 * Where the layers of the advanced mode come from.
 *
 * `auto` asks the layer route when it can answer — the model of that route is a seedream or
 * Nano Banana 3 one and a host of the route has a key — and falls back to the text role
 * otherwise. The choice can be forced with `stages.resolve.layerSource`.
 * @param {{ config?: object, imageModel?: string|null, channels?: Array<unknown>|null }} params
 * @returns {'seedream'|'nano-banana'|'gpt-image'|'director'}
 * @exports
 * @ai.hint pure
 */
export function resolveLayerSource({ config = null, imageModel = null, channels = null } = {}) {
    const asked = String(config?.stages?.resolve?.layerSource ?? 'auto').trim().toLowerCase();
    if (asked === 'seedream' || asked === 'director') return asked;
    if (asked === 'nano-banana' || asked === 'nanobanana' || asked === 'nano') return 'nano-banana';
    if (asked === 'gpt-image' || asked === 'gptimage' || asked === 'gpt-image-3' || asked === 'gpt-image-3.0') return 'gpt-image';
    const model = resolveLayerModel({ config, imageModel });
    const route = isSeedream55(model)
        ? 'seedream'
        : (isNanoBananaLayer(model)
            ? 'nano-banana'
            : (isGptImage3Layer(model) ? 'gpt-image' : 'director'));
    if (route === 'director') return 'director';
    // Without a host of the layer route the split cannot run: the text role answers instead.
    return Array.isArray(channels) && !channels.length ? 'director' : route;
}

/**
 * Run the resolve stage.
 * @param {object} state pipeline state
 * @param {Function} notify event callback
 * @returns {Promise<void>}
 * @ai.hint io
 */
export async function runResolve(state, notify = () => {}) {
    const {
        root, outDir = '.', config, roles, model, effort, advanced, warnings, toolset,
    } = state;
    const engine = config?.raster?.engine ?? 'auto';
    const chain = buildChain(state);
    const wantLayers = Boolean(advanced || config?.stages?.resolve?.layers);

    // Every screen points at the file that ended up on the disk — and that file has to be there.
    // One screen may have been cut into several: a collage is three screens, not one.
    const entries = [];
    const notes = [...(state?.decomposition?.notes ?? [])];
    // When the decompose stage named no screen, the files the later stages produced are the
    // screens: an answer that lists nothing is not an answer.
    const screens = Array.isArray(state?.screens) && state.screens.length
        ? state.screens
        : (state?.rectified ?? [])
            .filter((item) => item?.to)
            .map((item) => ({
                name: String(item.screen ?? '').trim() || 'screen',
                source: '',
                subReference: item.to,
                subReferenceKind: 'crop',
            }));
    for (const screen of screens) {
        const name = String(screen?.name ?? '').trim() || '(unnamed)';
        const traced = followChain(screen?.subReference, chain);
        const paths = traced.paths.length ? traced.paths : [traced.path];
        for (const [index, candidate] of paths.entries()) {
            const located = candidate
                ? await resolveInside(root, candidate, { allowRoot: false }).catch(() => null)
                : null;
            const info = located ? await stat(located.abs).catch(() => null) : null;
            if (!info?.isFile()) {
                notes.push(`The screen "${name}" has no file (${candidate || 'no path'}).`);
                entries.push({
                    screen: paths.length > 1 ? { ...screen, name: `${name}-${index + 1}` } : screen,
                    rel: null,
                    kind: '',
                    steps: traced.steps,
                    missing: true,
                });
                continue;
            }
            entries.push({
                screen: paths.length > 1
                    ? { ...screen, name: screen.name ? `${name}-${index + 1}` : name }
                    : screen,
                rel: candidate,
                kind: traced.kind || screen?.subReferenceKind || 'crop',
                steps: traced.steps,
                missing: false,
            });
        }
    }

    // A single picture is not a collage of screens: when the layer split was asked for and the
    // decompose stage produced no screen (a product photo, a watch, an illustration), the
    // reference itself is the screen the layers are cut from.
    if (!entries.some((entry) => entry.rel) && wantLayers) {
        const candidates = [
            ...(Array.isArray(state?.references) ? state.references : []),
            ...(Array.isArray(state?.images) ? state.images : []),
        ];
        for (const candidate of candidates) {
            const rel = toPosix(String(candidate ?? '').trim());
            if (!rel) continue;
            const located = await resolveInside(root, rel, { allowRoot: false }).catch(() => null);
            const info = located ? await stat(located.abs).catch(() => null) : null;
            if (!info?.isFile()) continue;
            const name = path.basename(rel).replace(/\.[^.]+$/, '') || 'screen';
            const screen = { name, source: rel, subReference: rel, subReferenceKind: 'crop' };
            entries.push({ screen, rel, kind: 'crop', steps: [], missing: false });
            notes.push(`The layer split works on the reference itself: ${rel}`);
            break;
        }
    }

    const resolved = {
        summary: state?.decomposition?.summary
            ?? `Decomposition of ${entries.length} screen(s)`,
        screens: entries.map((entry) => ({
            ...entry.screen,
            subReference: entry.rel,
            subReferenceKind: entry.kind,
            ...(entry.missing ? { missing: true } : {}),
        })),
        subReferences: entries.filter((entry) => entry.rel).map((entry) => ({
            path: entry.rel,
            screen: String(entry.screen?.name ?? '').trim(),
            kind: entry.kind,
            source: String(entry.screen?.source ?? '').trim(),
            note: entry.steps.length ? `produced by ${entry.steps.join(' → ')}` : '',
        })),
        notes,
        layers: [],
    };

    // The JSON is written before the layer split: the answer of the pipeline exists even when the
    // split is slow or fails, and the screens of the decomposition can be read while it runs.
    const jsonPath = path.join(root, outDir, DECOMPOSITION_FILE);
    await mkdir(path.dirname(jsonPath), { recursive: true });
    // The sheet of the decomposition is written whole: a reader never sees half of it.
    await writeFileAtomic(jsonPath, `${JSON.stringify(resolved, null, 2)}\n`);
    state.decomposition = resolved;
    state.screens = resolved.screens;
    state.outputPath = jsonPath;
    notify({
        type: 'resolve.json',
        path: jsonPath,
        screens: resolved.screens.length,
        files: resolved.subReferences.length,
    });

    // Advanced mode: one screen split into layers.
    if (wantLayers) {
        const target = entries.find((entry) => entry.rel);
        if (!target) {
            warnings.push('resolve: there is no screen to split into layers');
        } else {
            const split = await splitLayers({
                root,
                outDir,
                target: target.rel,
                config,
                roles,
                model,
                effort,
                toolset,
                engine,
                warnings,
                client: state?.client ?? null,
                imageModel: state?.imageModel ?? config?.imageModel ?? null,
                notify,
            });
            resolved.layers = split.layers;
            if (split.response) {
                resolved.layerResponse = split.response;
                notify({ type: 'resolve.layers.response', ...split.response });
            }
            if (split.fill) resolved.layerFill = split.fill;
            if (split.layers.length || split.svg) {
                resolved.layersTarget = target.rel;
                resolved.layerFrame = split.frame;
                if (split.base) resolved.layerBase = split.base;
                notify({ type: 'resolve.layers', count: split.layers.length, target: target.rel });
                if (split.svg) {
                    resolved.layerFormat = 'svg';
                    resolved.layerSvg = split.svg;
                    notify({ type: 'resolve.layers.svg', ...split.svg });
                } else {
                    // One file with the layers as native JPEG XL layers: the base is the canvas,
                    // every transparent layer blends at its box, and the lossless codestream
                    // reconstructs the composite pixel for pixel.
                    try {
                        const packed = await packLayersToJxl({
                            root,
                            outDir,
                            target: target.rel,
                            frame: split.frame,
                            base: split.base ?? null,
                            layers: split.layers,
                            fill: split.fill ?? null,
                            engine,
                        });
                        resolved.layerJxl = packed;
                        notify({ type: 'resolve.layers.jxl', ...packed });
                    } catch (error) {
                        warnings.push(`resolve: the layers were not packed into JPEG XL (${error?.message ?? error})`);
                    }
                }
            } else {
                warnings.push('resolve: the layer split produced no layers');
            }
        }
    }

    await writeFileAtomic(jsonPath, `${JSON.stringify(resolved, null, 2)}\n`);

    notify({
        type: 'resolve.done',
        path: jsonPath,
        screens: resolved.screens.length,
        layers: resolved.layers.length,
        screenFiles: resolved.subReferences.map((entry) => entry.path),
    });
}

/**
 * Split one screen into layers: the role names them with a box, the harness cuts the pixels.
 * @param {{ root: string, outDir: string, target: string, config: object, roles: object,
 *   model: string|null, effort: string|null, toolset: object|null, engine: string,
 *   warnings: string[], client?: object|null, imageModel?: string|null, notify?: Function }} params
 * @returns {Promise<{ layers: object[], frame: object|null, base?: object|null }>}
 * @ai.hint io
 */
async function splitLayers({ root, outDir, target, config, roles, model, effort, toolset, engine, warnings,
    client = null, imageModel = null, notify = () => {} }) {
    // The layer route is a route of its own: the host that serves seedream-5.5 is not the host
    // that repairs a picture, and the key of that host is a key of its own.
    const layerModel = resolveLayerModel({ config, imageModel });
    const layerFormat = String(config?.stages?.resolve?.layerFormat ?? 'png').trim().toLowerCase() === 'svg'
        ? 'svg'
        : 'png';
    const askedSource = String(config?.stages?.resolve?.layerSource ?? 'auto').trim().toLowerCase();
    if (layerFormat === 'svg' && askedSource !== 'director') {
        // The editable multi-layer SVG is a native mode of Nano Banana 3 only: a picture model
        // of the repairs cannot answer it, so the SVG route asks the Nano Banana family itself.
        const svgModel = isNanoBananaLayer(layerModel) ? layerModel : NANO_BANANA_MODEL;
        const svgChannels = typeof client?.channels === 'function' ? client.channels('layers', svgModel) : [];
        if (!svgChannels.length) {
            warnings.push('resolve: no image backend of the layer route has a key — the SVG layers need Gemini Nano Banana 3');
            return { layers: [], frame: null, base: null, svg: null };
        }
        return await splitLayersWithNanoSvg({
            root, outDir, target, config, channels: svgChannels, model: svgModel, engine, warnings, notify,
        });
    }
    const channels = typeof client?.channels === 'function' ? client.channels('layers', layerModel) : [];
    const source = resolveLayerSource({ config, imageModel, channels });
    if (source === 'seedream') {
        return await splitLayersWithSeedream({ root, outDir, target, config, channels, model: layerModel, engine, warnings, notify });
    }
    if (source === 'nano-banana') {
        return await splitLayersWithNanoBanana({ root, outDir, target, config, channels, model: layerModel, engine, warnings, notify });
    }
    if (source === 'gpt-image') {
        return await splitLayersWithGptImage({ root, outDir, target, config, channels, model: layerModel, engine, warnings, notify });
    }
    if (isSeedream55(layerModel) || isNanoBananaLayer(layerModel) || isGptImage3Layer(layerModel)) {
        // The route of the layers is up, but no host of it has a key: the text role answers.
        warnings.push('resolve: no image backend of the layer route has a key — the text role splits the screen instead');
    }
    return await splitLayersWithDirector({ root, outDir, target, config, roles, model, effort, toolset, engine, warnings });
}

/**
 * Split one screen into layers with the image model: the model answers with a base picture and
 * transparent PNG layers, and the harness brings every layer file to the size of its box.
 *
 * The correction is the point of this path. The model scales every layer on its own to the chosen
 * tier, so the file of a layer is not the frame of its box: "each layer is scaled separately, so
 * the file size may differ from the bounding_box. When assembling, bring the layer to `w × h` and
 * place it at `(x, y)`." A layer written as it came would carry the size of its own canvas and the
 * box would say something else, and the two would not agree on the picture.
 * @param {{ root: string, outDir: string, target: string, config: object, channels: object[],
 *   model: string, engine: string, warnings: string[], notify?: Function }} params
 * @returns {Promise<{ layers: object[], frame: object|null, base: object|null }>}
 * @ai.hint io
 */
async function splitLayersWithSeedream({ root, outDir, target, config, channels, model, engine, warnings, notify = () => {} }) {
    const abs = path.resolve(root, target);
    const bytes = await readFile(abs).catch(() => null);
    if (!bytes) {
        warnings.push(`resolve: cannot read ${target}`);
        return { layers: [], frame: null, base: null };
    }
    const screenFrame = await rasterInfo(abs, { cwd: root, engine }).catch(() => null);
    if (!screenFrame?.width || !screenFrame?.height) {
        warnings.push(`resolve: cannot read the frame of ${target}`);
        return { layers: [], frame: null, base: null };
    }
    // The vendor refuses an input of more than 30 MiB or 36 million pixels.
    if (bytes.length > SEEDREAM_INPUT_MAX_BYTES) {
        warnings.push(`resolve: ${target} is too big for the seedream split (${bytes.length} bytes)`);
        return { layers: [], frame: null, base: null };
    }
    if (screenFrame.width * screenFrame.height > SEEDREAM_INPUT_MAX_PIXELS) {
        warnings.push(`resolve: ${target} is too big for the seedream split `
            + `(${screenFrame.width}x${screenFrame.height} pixels)`);
        return { layers: [], frame: null, base: null };
    }

    if (!channels.length) {
        warnings.push('resolve: no image backend is configured for the seedream layer split');
        return { layers: [], frame: null, base: null };
    }

    const maxLayers = Number.isSafeInteger(config?.stages?.resolve?.maxLayers)
        ? Math.max(0, config.stages.resolve.maxLayers)
        : 32;
    if (!maxLayers) {
        warnings.push('resolve: the layer split is disabled by the layer limit');
        return { layers: [], frame: null, base: null };
    }

    const layersDir = path.join(root, outDir, LAYERS_DIR);
    await mkdir(layersDir, { recursive: true });

    // The vendor counts the base among the outputs, so a request for N layers asks for N + 1.
    // A prompt of the config wins even when it is empty: with the OCR on, a prompt is known to
    // cost the recognition, and an empty prompt is the way to ask for the text alone.
    const asked = config?.stages?.resolve?.layerPrompt;
    const prompt = typeof asked === 'string' ? asked.trim() : TIGHT_BOX_PROMPT;
    let decomposition;
    try {
        decomposition = await decomposeLayers({
            channels,
            model,
            source: { bytes, mime: sniffImage(bytes).mime },
            prompt,
            size: config?.stages?.resolve?.layerSize ?? 'auto',
            maxImages: Math.min(100, maxLayers + 1),
            textRecognition: config?.stages?.resolve?.textRecognition !== false,
            coordinateFrame: { width: screenFrame.width, height: screenFrame.height },
            onPoll: (data) => notify({ type: 'resolve.layers.poll', ...data }),
            onWarn: (message) => warnings.push(`resolve: ${message}`),
        });
    } catch (error) {
        warnings.push(`resolve: the seedream layer split failed (${model}): ${error?.message ?? error}`);
        return { layers: [], frame: null, base: null };
    }

    // The base picture is the canvas the boxes live in, so it is written first and its own size
    // becomes the frame of the layers.
    const layerResponse = await saveLayerResponse({
        root,
        layersDir,
        route: 'seedream',
        model: decomposition.model ?? model,
        host: decomposition.host,
        taskId: decomposition.taskId,
        target,
        prompt,
        response: decomposition.raw,
    });
    let base = null;
    let baseFrame = decomposition.base?.size?.width
        ? { width: decomposition.base.size.width, height: decomposition.base.size.height }
        : null;
    if (decomposition.base?.url) {
        const baseBytes = await downloadImageBytes(decomposition.base.url);
        if (baseBytes) {
            const baseFile = path.join(layersDir, '00-base.png');
            await writeFile(baseFile, baseBytes);
            const info = await rasterInfo(baseFile, { cwd: root, engine }).catch(() => null);
            if (info?.width && info?.height) baseFrame = { width: info.width, height: info.height };
            base = { path: toPosix(path.relative(root, baseFile)), frame: baseFrame };
        } else {
            warnings.push('resolve: the base picture of the decomposition was not downloaded');
        }
    }
    if (!baseFrame) baseFrame = { width: screenFrame.width, height: screenFrame.height };

    // The boxes are read on the canvas of the base; the frame of the screen that was sent is only
    // the fallback for an answer that reports neither.
    const parsed = parseLayerDecomposition(decomposition.raw, { baseFrame, coordinateFrame: screenFrame });

    const layers = [];
    for (const raw of parsed.layers) {
        if (layers.length >= maxLayers) {
            warnings.push(`resolve: more than ${maxLayers} layer(s) are kept`);
            break;
        }
        const name = layerSlug(raw?.name, raw?.index ?? layers.length);
        const box = raw?.box ? clampBox(raw.box, baseFrame) : null;
        if (!box) {
            warnings.push(`resolve: the layer "${name}" has no usable box`);
            continue;
        }
        const image = await downloadImageBytes(raw.url);
        if (!image) {
            warnings.push(`resolve: the layer "${name}" was not downloaded`);
            continue;
        }
        const file = `${String(layers.length + 1).padStart(2, '0')}-${name}.png`;
        const output = path.join(layersDir, file);
        await writeFile(output, image);
        // The correction: the file of the layer is scaled on its own, so it is brought to the box.
        let fitted = null;
        try {
            fitted = await rasterFitToBox({
                input: output,
                output,
                width: box.width,
                height: box.height,
                cwd: root,
                engine,
            });
        } catch (error) {
            warnings.push(`resolve: the layer "${name}" was not fitted to its box (${error?.message ?? error})`);
        }
        if (fitted && fitted.aspectDiff > 0.05) {
            warnings.push(`resolve: the layer "${name}" was drawn in a different proportion than its box `
                + `(${(fitted.aspectDiff * 100).toFixed(1)}%)`);
        }
        layers.push({
            name,
            description: String(raw?.description ?? '').trim(),
            path: toPosix(path.relative(root, output)),
            screen: target,
            box,
            z: Number.isFinite(raw?.z) ? raw.z : layers.length,
            ...(raw?.text ? { text: { text: raw.text.text, lines: raw.text.lines } } : {}),
        });
    }

    let fill = null;
    try {
        const repaired = await repairSplitGaps({
            root, layersDir, target, base, baseFrame, layers, engine, warnings,
        });
        base = repaired.base;
        fill = repaired.fill;
    } catch (error) {
        warnings.push(`resolve: the layer gaps were not repaired (${error?.message ?? error})`);
    }
    return { layers, frame: baseFrame, base, response: layerResponse, fill };
}

/**
 * Split one screen into layers with Gemini Nano Banana 3: the model answers with the opaque
 * background first and transparent PNG layers aligned to the original canvas, so every layer
 * is placed at the origin of the base frame instead of a bounding box.
 * @param {{ root: string, outDir: string, target: string, config: object, channels: object[],
 *   model: string, engine: string, warnings: string[], notify?: Function }} params
 * @returns {Promise<{ layers: object[], frame: object|null, base: object|null }>}
 * @ai.hint io
 */
async function splitLayersWithNanoBanana({ root, outDir, target, config, channels, model, engine, warnings, notify = () => {} }) {
    const abs = path.resolve(root, target);
    const bytes = await readFile(abs).catch(() => null);
    if (!bytes) {
        warnings.push(`resolve: cannot read ${target}`);
        return { layers: [], frame: null, base: null };
    }
    const screenFrame = await rasterInfo(abs, { cwd: root, engine }).catch(() => null);
    if (!screenFrame?.width || !screenFrame?.height) {
        warnings.push(`resolve: cannot read the frame of ${target}`);
        return { layers: [], frame: null, base: null };
    }
    if (bytes.length > NANO_BANANA_INPUT_MAX_BYTES) {
        warnings.push(`resolve: ${target} is too big for the Nano Banana 3 split (${bytes.length} bytes)`);
        return { layers: [], frame: null, base: null };
    }
    if (!channels.length) {
        warnings.push('resolve: no image backend is configured for the Nano Banana 3 layer split');
        return { layers: [], frame: null, base: null };
    }
    const maxLayers = Number.isSafeInteger(config?.stages?.resolve?.maxLayers)
        ? Math.max(0, config.stages.resolve.maxLayers)
        : 32;
    if (!maxLayers) {
        warnings.push('resolve: the layer split is disabled by the layer limit');
        return { layers: [], frame: null, base: null };
    }

    const layersDir = path.join(root, outDir, LAYERS_DIR);
    await mkdir(layersDir, { recursive: true });

    const asked = config?.stages?.resolve?.layerPrompt;
    const prompt = typeof asked === 'string' && asked.trim() ? asked.trim() : NANO_LAYER_PROMPT;
    let decomposition;
    try {
        decomposition = await decomposeNanoBananaLayers({
            channels,
            model,
            source: { bytes, mime: sniffImage(bytes).mime },
            prompt,
            size: config?.stages?.resolve?.layerSize ?? 'auto',
            coordinateFrame: { width: screenFrame.width, height: screenFrame.height },
            onPoll: (data) => notify({ type: 'resolve.layers.poll', ...data }),
            onWarn: (message) => warnings.push(`resolve: ${message}`),
        });
    } catch (error) {
        warnings.push(`resolve: the Nano Banana 3 layer split failed (${model}): ${error?.message ?? error}`);
        return { layers: [], frame: null, base: null, response: null };
    }

    const layerResponse = await saveLayerResponse({
        root,
        layersDir,
        route: 'nano-banana',
        model: decomposition.model ?? model,
        host: decomposition.host,
        taskId: decomposition.taskId,
        target,
        prompt,
        response: decomposition.raw,
    });

    let base = null;
    let baseFrame = decomposition.base?.size?.width && decomposition.base?.size?.height
        ? { width: decomposition.base.size.width, height: decomposition.base.size.height }
        : null;
    if (decomposition.base?.url) {
        const baseBytes = await downloadImageBytes(decomposition.base.url);
        if (baseBytes) {
            const baseFile = path.join(layersDir, '00-base.png');
            await writeFile(baseFile, baseBytes);
            const info = await rasterInfo(baseFile, { cwd: root, engine }).catch(() => null);
            if (info?.width && info?.height) baseFrame = { width: info.width, height: info.height };
            base = { path: toPosix(path.relative(root, baseFile)), frame: baseFrame };
        } else {
            warnings.push('resolve: the base picture of the Nano Banana 3 decomposition was not downloaded');
        }
    }
    if (!baseFrame) baseFrame = { width: screenFrame.width, height: screenFrame.height };

    const layers = [];
    for (const raw of decomposition.layers) {
        if (layers.length >= maxLayers) {
            warnings.push(`resolve: more than ${maxLayers} layer(s) are kept`);
            break;
        }
        const name = layerSlug(raw?.name, layers.length);
        const image = await downloadImageBytes(raw.url);
        if (!image) {
            warnings.push(`resolve: the layer "${name}" was not downloaded`);
            continue;
        }
        const file = `${String(layers.length + 1).padStart(2, '0')}-${name}.png`;
        const output = path.join(layersDir, file);
        await writeFile(output, image);
        // The Nano Banana layers are aligned to the original canvas; bring a layer that came
        // back in another frame to the canvas of the base so the composite stays pixel-aligned.
        let fitted = null;
        try {
            fitted = await rasterFitToBox({
                input: output,
                output,
                width: baseFrame.width,
                height: baseFrame.height,
                cwd: root,
                engine,
            });
        } catch (error) {
            warnings.push(`resolve: the layer "${name}" was not fitted to the base frame (${error?.message ?? error})`);
        }
        if (fitted && fitted.aspectDiff > 0.05) {
            warnings.push(`resolve: the layer "${name}" was drawn in a different proportion than the base frame `
                + `(${(fitted.aspectDiff * 100).toFixed(1)}%)`);
        }
        layers.push({
            name,
            description: String(raw?.description ?? '').trim(),
            path: toPosix(path.relative(root, output)),
            screen: target,
            box: { x: 0, y: 0, width: baseFrame.width, height: baseFrame.height },
            z: Number.isFinite(raw?.z) ? raw.z : layers.length + 1,
        });
    }
    return { layers, frame: baseFrame, base, response: layerResponse };
}

/**
 * Split one screen into layers with the future gpt-image-3 family.
 *
 * The vendor mode is the same `layer_decomposition` shape as the other layer routes: the
 * answer is a base picture first, then transparent PNG layers. A layer may be full-canvas
 * aligned (no box) or carry a bounding box in the base frame; the harness handles both.
 * The layers are written under the same `layers/` directory as the other routes and packed
 * into JPEG XL by the resolve stage afterwards.
 * @param {{ root: string, outDir: string, target: string, config: object, channels: object[],
 *   model: string, engine: string, warnings: string[], notify?: Function }} params
 * @returns {Promise<{ layers: object[], frame: object|null, base: object|null }>}
 * @ai.hint io
 */
async function splitLayersWithGptImage({ root, outDir, target, config, channels, model, engine, warnings, notify = () => {} }) {
    const abs = path.resolve(root, target);
    const bytes = await readFile(abs).catch(() => null);
    if (!bytes) {
        warnings.push(`resolve: cannot read ${target}`);
        return { layers: [], frame: null, base: null };
    }
    const screenFrame = await rasterInfo(abs, { cwd: root, engine }).catch(() => null);
    if (!screenFrame?.width || !screenFrame?.height) {
        warnings.push(`resolve: cannot read the frame of ${target}`);
        return { layers: [], frame: null, base: null };
    }
    if (!channels.length) {
        warnings.push('resolve: no image backend is configured for the gpt-image-3 layer split');
        return { layers: [], frame: null, base: null };
    }
    const maxLayers = Number.isSafeInteger(config?.stages?.resolve?.maxLayers)
        ? Math.max(0, config.stages.resolve.maxLayers)
        : 32;
    if (!maxLayers) {
        warnings.push('resolve: the layer split is disabled by the layer limit');
        return { layers: [], frame: null, base: null };
    }

    const layersDir = path.join(root, outDir, LAYERS_DIR);
    await mkdir(layersDir, { recursive: true });

    const asked = config?.stages?.resolve?.layerPrompt;
    const prompt = typeof asked === 'string' && asked.trim() ? asked.trim() : GPT_IMAGE_LAYER_PROMPT;
    let decomposition;
    try {
        decomposition = await decomposeGptImageLayers({
            channels,
            model,
            source: { bytes, mime: sniffImage(bytes).mime },
            prompt,
            size: config?.stages?.resolve?.layerSize ?? 'auto',
            coordinateFrame: { width: screenFrame.width, height: screenFrame.height },
            onPoll: (data) => notify({ type: 'resolve.layers.poll', ...data }),
            onWarn: (message) => warnings.push(`resolve: ${message}`),
        });
    } catch (error) {
        warnings.push(`resolve: the gpt-image-3 layer split failed (${model}): ${error?.message ?? error}`);
        return { layers: [], frame: null, base: null, response: null };
    }

    const layerResponse = await saveLayerResponse({
        root,
        layersDir,
        route: 'gpt-image',
        model: decomposition.model ?? model,
        host: decomposition.host,
        taskId: decomposition.taskId,
        target,
        prompt,
        response: decomposition.raw,
    });

    let base = null;
    let baseFrame = decomposition.base?.size?.width && decomposition.base?.size?.height
        ? { width: decomposition.base.size.width, height: decomposition.base.size.height }
        : null;
    if (decomposition.base?.url) {
        const baseBytes = await downloadImageBytes(decomposition.base.url);
        if (baseBytes) {
            const baseFile = path.join(layersDir, '00-base.png');
            await writeFile(baseFile, baseBytes);
            const info = await rasterInfo(baseFile, { cwd: root, engine }).catch(() => null);
            if (info?.width && info?.height) baseFrame = { width: info.width, height: info.height };
            base = { path: toPosix(path.relative(root, baseFile)), frame: baseFrame };
        } else {
            warnings.push('resolve: the base picture of the gpt-image-3 decomposition was not downloaded');
        }
    }
    if (!baseFrame) baseFrame = { width: screenFrame.width, height: screenFrame.height };

    const layers = [];
    for (const raw of decomposition.layers) {
        if (layers.length >= maxLayers) {
            warnings.push(`resolve: more than ${maxLayers} layer(s) are kept`);
            break;
        }
        const name = layerSlug(raw?.name, layers.length);
        const image = await downloadImageBytes(raw.url);
        if (!image) {
            warnings.push(`resolve: the layer "${name}" was not downloaded`);
            continue;
        }
        const file = `${String(layers.length + 1).padStart(2, '0')}-${name}.png`;
        const output = path.join(layersDir, file);
        await writeFile(output, image);
        // A boxed layer is brought to its box; a full-canvas layer to the base frame.
        const box = raw?.box ? clampBox(raw.box, baseFrame) : null;
        const targetFrame = box ?? baseFrame;
        let fitted = null;
        try {
            fitted = await rasterFitToBox({
                input: output,
                output,
                width: targetFrame.width,
                height: targetFrame.height,
                cwd: root,
                engine,
            });
        } catch (error) {
            warnings.push(`resolve: the layer "${name}" was not fitted to its ${box ? 'box' : 'base frame'} (${error?.message ?? error})`);
        }
        if (fitted && fitted.aspectDiff > 0.05) {
            warnings.push(`resolve: the layer "${name}" was drawn in a different proportion than its ${box ? 'box' : 'base frame'} `
                + `(${(fitted.aspectDiff * 100).toFixed(1)}%)`);
        }
        layers.push({
            name,
            description: String(raw?.description ?? '').trim(),
            path: toPosix(path.relative(root, output)),
            screen: target,
            box: box ?? { x: 0, y: 0, width: baseFrame.width, height: baseFrame.height },
            z: Number.isFinite(raw?.z) ? raw.z : layers.length + 1,
        });
    }
    return { layers, frame: baseFrame, base, response: layerResponse };
}

/**
 * Turn one screen into an editable multi-layer SVG document with Gemini Nano Banana 3.
 *
 * The native SVG task answers one SVG with named top-level layer groups plus a PNG preview.
 * The whole document is saved as `layers/00-layers.svg`, the preview as `layers/00-preview.png`,
 * and every top-level layer group is also cut into its own SVG document (`layers/NN-<name>.svg`)
 * with the shared defs repeated, so the layers can be listed like any other layer of the
 * decomposition and edited separately.
 * @param {{ root: string, outDir: string, target: string, config: object, channels: object[],
 *   model: string, engine: string, warnings: string[], notify?: Function }} params
 * @returns {Promise<{ layers: object[], frame: object|null, base: null, svg: object|null }>}
 * @ai.hint io
 */
async function splitLayersWithNanoSvg({ root, outDir, target, config, channels, model, engine, warnings, notify = () => {} }) {
    const abs = path.resolve(root, target);
    const bytes = await readFile(abs).catch(() => null);
    if (!bytes) {
        warnings.push(`resolve: cannot read ${target}`);
        return { layers: [], frame: null, base: null, svg: null };
    }
    const screenFrame = await rasterInfo(abs, { cwd: root, engine }).catch(() => null);
    if (!screenFrame?.width || !screenFrame?.height) {
        warnings.push(`resolve: cannot read the frame of ${target}`);
        return { layers: [], frame: null, base: null, svg: null };
    }
    if (bytes.length > NANO_BANANA_INPUT_MAX_BYTES) {
        warnings.push(`resolve: ${target} is too big for the Nano Banana 3 SVG split (${bytes.length} bytes)`);
        return { layers: [], frame: null, base: null, svg: null };
    }
    if (!channels.length) {
        warnings.push('resolve: no image backend is configured for the Nano Banana 3 SVG layer split');
        return { layers: [], frame: null, base: null, svg: null };
    }
    const maxLayers = Number.isSafeInteger(config?.stages?.resolve?.maxLayers)
        ? Math.max(0, config.stages.resolve.maxLayers)
        : 32;
    if (!maxLayers) {
        warnings.push('resolve: the layer split is disabled by the layer limit');
        return { layers: [], frame: null, base: null, svg: null };
    }

    const layersDir = path.join(root, outDir, LAYERS_DIR);
    await mkdir(layersDir, { recursive: true });

    const asked = config?.stages?.resolve?.layerPrompt;
    const prompt = typeof asked === 'string' && asked.trim() ? asked.trim() : NANO_BANANA_SVG_PROMPT;
    let decomposition;
    try {
        decomposition = await decomposeNanoBananaSvg({
            channels,
            model,
            source: { bytes, mime: sniffImage(bytes).mime },
            prompt,
            size: `${screenFrame.width}x${screenFrame.height}`,
            resolution: config?.stages?.resolve?.layerSize ?? 'auto',
            onPoll: (data) => notify({ type: 'resolve.layers.poll', ...data }),
            onWarn: (message) => warnings.push(`resolve: ${message}`),
        });
    } catch (error) {
        warnings.push(`resolve: the Nano Banana 3 SVG layer split failed (${model}): ${error?.message ?? error}`);
        return { layers: [], frame: null, base: null, svg: null, response: null };
    }

    const layerResponse = await saveLayerResponse({
        root,
        layersDir,
        route: 'nano-banana-svg',
        model: decomposition.model ?? model,
        host: decomposition.host,
        taskId: decomposition.taskId,
        target,
        prompt,
        response: decomposition.raw,
    });

    const svgBytes = await downloadImageBytes(decomposition.svg);
    if (!svgBytes) {
        warnings.push('resolve: the SVG document of the Nano Banana 3 split was not downloaded');
        return { layers: [], frame: null, base: null, svg: null, response: layerResponse };
    }
    if (!isSvgDocument(svgBytes)) {
        warnings.push('resolve: the Nano Banana 3 split answered with a document that is not an SVG');
        return { layers: [], frame: null, base: null, svg: null, response: layerResponse };
    }
    const svgFile = path.join(layersDir, '00-layers.svg');
    await writeFile(svgFile, svgBytes);
    const svgRel = toPosix(path.relative(root, svgFile));

    let previewRel = null;
    if (decomposition.preview) {
        const previewBytes = await downloadImageBytes(decomposition.preview);
        if (previewBytes?.length) {
            const previewFile = path.join(layersDir, '00-preview.png');
            await writeFile(previewFile, previewBytes);
            previewRel = toPosix(path.relative(root, previewFile));
        }
    }
    if (!previewRel) {
        try {
            const previewFile = path.join(layersDir, '00-preview.png');
            await rasterizeSvg({
                input: svgRel,
                output: toPosix(path.relative(root, previewFile)),
                cwd: root,
                engine,
            });
            previewRel = toPosix(path.relative(root, previewFile));
        } catch (error) {
            warnings.push(`resolve: the SVG preview was not rendered (${error?.message ?? error})`);
        }
    }

    const parsed = splitSvgLayers(svgBytes.toString('utf8'));
    const layers = [];
    for (const group of parsed.layers) {
        if (layers.length >= maxLayers) {
            warnings.push(`resolve: more than ${maxLayers} SVG layer(s) are kept`);
            break;
        }
        const name = layerSlug(group.name, group.index ?? layers.length);
        const file = `${String(layers.length + 1).padStart(2, '0')}-${name}.svg`;
        const output = path.join(layersDir, file);
        await writeFile(output, group.svg, 'utf8');
        layers.push({
            name,
            description: '',
            path: toPosix(path.relative(root, output)),
            screen: target,
            box: { x: 0, y: 0, width: screenFrame.width, height: screenFrame.height },
            z: layers.length + 1,
            format: 'svg',
            svgLayer: group.id ?? null,
        });
    }
    if (!parsed.layers.length) {
        warnings.push('resolve: the SVG document carries no top-level layer groups — it is kept whole');
    }
    return {
        layers,
        frame: screenFrame,
        base: null,
        response: layerResponse,
        svg: {
            format: 'svg',
            path: svgRel,
            preview: previewRel,
            model: decomposition.model ?? model,
            response: layerResponse?.path ?? null,
            bytes: svgBytes.length,
            width: screenFrame.width,
            height: screenFrame.height,
            layers: parsed.layers.map((group, index) => ({
                id: group.id,
                name: group.name,
                path: layers[index]?.path ?? null,
            })),
        },
    };
}

/**
 * Split one screen into layers: the role names them with a box, the harness cuts the pixels.
 * @param {{ root: string, outDir: string, target: string, config: object, roles: object,
 *   model: string|null, effort: string|null, toolset: object|null, engine: string,
 *   warnings: string[] }} params
 * @returns {Promise<{ layers: object[], frame: object|null }>}
 * @ai.hint io
 */
async function splitLayersWithDirector({ root, outDir, target, config, roles, model, effort, toolset, engine, warnings }) {
    const abs = path.resolve(root, target);
    const bytes = await readFile(abs).catch(() => null);
    if (!bytes) {
        warnings.push(`resolve: cannot read ${target}`);
        return { layers: [], frame: null };
    }
    const frame = await rasterInfo(abs, { cwd: root, engine }).catch(() => null);
    if (!frame?.width || !frame?.height) {
        warnings.push(`resolve: cannot read the frame of ${target}`);
        return { layers: [], frame: null };
    }

    // The model sees a copy that fits into its frame; the boxes it answers with belong to that
    // copy, so the scale is remembered and the boxes are mapped back.
    let copy = bytes;
    let modelFrame = { width: frame.width, height: frame.height };
    try {
        const scaled = await downscaleToMaxSide(bytes, {
            maxSide: config?.image?.maxSide ?? null,
            maxMegapixels: config?.image?.maxMegapixels ?? null,
            engine,
        });
        copy = scaled.bytes;
        modelFrame = { width: scaled.width, height: scaled.height };
    } catch {
        // The picture goes to the model as it is; the boxes are then already in the source pixels.
    }

    const extraTools = toolset?.specsFor
        ? toolset.specsFor('director', DIRECTOR_TOOLS)
        : toolSpecs(config?.tools ?? {}, {
            role: 'director',
            names: DIRECTOR_TOOLS,
            imageApi: Boolean(config?.imageModel),
        });

    const resolvedRole = roles?.resolve?.('director');
    const brief = 'Split this screen into its visual layers: the background, the panels, the cards, the images, '
        + 'the icons and every block of text.\n'
        + 'Name every layer in English with Latin letters and digits only (nav-logo, hero-badge, price-card-1).\n'
        + 'The harness cuts the layers out of the picture itself, so write no file and give the box of every layer '
        + 'in the pixels of the picture you see.';
    const answer = await roles?.run?.('director', {
        text: `Screen: ${target}\nReturn the layers of this screen.`,
        parts: [imagePart(copy, sniffImage(copy).mime)],
        instructions: [resolvedRole?.instructions ?? ROLE_INSTRUCTIONS.director, brief].join('\n\n'),
        schema: LAYERS_SCHEMA,
        schemaName: 'layers',
        maxTurns: 1,
        model,
        effort,
        extraTools,
    });

    const named = Array.isArray(answer?.data?.layers) ? answer.data.layers : [];
    if (!named.length) return { layers: [], frame: null };

    const maxLayers = Number.isSafeInteger(config?.stages?.resolve?.maxLayers)
        ? Math.max(0, config.stages.resolve.maxLayers)
        : 32;
    const scaleX = modelFrame.width ? frame.width / modelFrame.width : 1;
    const scaleY = modelFrame.height ? frame.height / modelFrame.height : 1;
    const layersDir = path.join(root, outDir, LAYERS_DIR);
    await mkdir(layersDir, { recursive: true });

    const layers = [];
    for (const [index, raw] of named.entries()) {
        if (layers.length >= maxLayers) {
            warnings.push(`resolve: more than ${maxLayers} layer(s) are kept`);
            break;
        }
        const name = layerSlug(raw?.name, index);
        const box = clampBox({
            x: Number(raw?.x) * scaleX,
            y: Number(raw?.y) * scaleY,
            width: Number(raw?.width) * scaleX,
            height: Number(raw?.height) * scaleY,
        }, frame);
        if (!box) {
            warnings.push(`resolve: the layer "${name}" has no usable box`);
            continue;
        }
        const file = `${String(layers.length + 1).padStart(2, '0')}-${name}.png`;
        const output = path.join(layersDir, file);
        try {
            await rasterCrop({
                input: abs,
                output,
                x: box.x,
                y: box.y,
                width: box.width,
                height: box.height,
                cwd: root,
                engine,
            });
        } catch (error) {
            warnings.push(`resolve: the layer "${name}" was not cut (${error?.message ?? error})`);
            continue;
        }
        layers.push({
            name,
            description: String(raw?.description ?? '').trim(),
            path: toPosix(path.relative(root, output)),
            screen: target,
            box,
        });
    }

    return { layers, frame: { width: frame.width, height: frame.height } };
}
