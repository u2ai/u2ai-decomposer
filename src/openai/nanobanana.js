/**
 * @file src/openai/nanobanana.js
 * @module openai/nanobanana
 * @purpose API layer for Gemini Nano Banana 3 layer decomposition on APIMart: the request
 *          body, the task runner, and the ordered base + transparent PNG layers.
 *
 *   The vendor route is `POST /v1/images/generations` with `layer_decomposition: true` and a
 *   required `prompt`. The answer is an asynchronous task whose `data.result.images[].url[]`
 *   holds the restored opaque background first and then transparent PNG layers aligned to the
 *   original canvas, bottom to top. Unlike seedream-5.5, the layers have no bounding boxes —
 *   they are full-canvas images, so they are placed at (0, 0) of the base frame.
 *
 * @depends openai/errors, openai/seedream, shared/media-jxl
 * @usedBy stages/resolve, openai/client
 * @exports NANO_BANANA_MODEL, NANO_BANANA_EXT_MODEL, NANO_BANANA_API_MODEL, NANO_BANANA_LAYER_PROMPT,
 *   NANO_BANANA_SVG_PROMPT, NANO_BANANA_LAYER_RESOLUTIONS, NANO_BANANA_INPUT_MAX_BYTES,
 *   isNanoBananaLayer, isNanoBananaExt, nanoBananaApiModel, nanoBananaLayerResolution,
 *   nanoBananaLayerDecompositionBody, nanoBananaSvgBody, parseNanoBananaLayers,
 *   parseNanoBananaSvg, decomposeNanoBananaLayers, decomposeNanoBananaSvg
 * @ai.tags images, nano-banana, decomposition, layers, svg
 * @ai.hint io
 */

import { ApiError } from '@u2ai/shared/openai-errors';
import { isJxlBytes, jxlDecodePng } from '@u2ai/shared/media-jxl';
import { nearestNanoBananaRatio } from './images.js';
import { isSvgDocument } from '../image/layers-svg.js';
import { runTask } from './seedream.js';

/** Canonical model id of the Nano Banana 3 family in the house. */
export const NANO_BANANA_MODEL = 'google/gemini-nano-banana-3';

/** Canonical model id of the Nano Banana 3 Ext family (native SVG layering and batching). */
export const NANO_BANANA_EXT_MODEL = 'google/gemini-nano-banana-3-ext';

/** The model id APIMart expects for the official Nano Banana 3 route. */
export const NANO_BANANA_API_MODEL = 'gemini-nano-banana-3';

/** The default prompt of a Nano Banana 3 layer split. */
export const NANO_BANANA_LAYER_PROMPT = 'Decompose this image into layers: keep the complete opaque background as the first image, '
    + 'then put every distinct foreground object or element on its own transparent PNG layer aligned to the original canvas, '
    + 'in bottom-to-top order. Do not restyle, move, crop or redraw anything: keep the original pixels, positions and proportions.';

/** The default prompt of a Nano Banana 3 multi-layer SVG conversion. */
export const NANO_BANANA_SVG_PROMPT = 'Convert this image into an editable multi-layer SVG document. '
    + 'Keep the source canvas size, proportions and the exact positions of every element. '
    + 'Organize the artwork into logical layers in bottom-to-top order (background first, then each distinct object, group and text block) '
    + 'and give every layer group a clear name/id so it can be selected and edited separately. '
    + 'Use vector shapes and real <text> elements where possible; keep embedded raster only for details that cannot be vectorized. '
    + 'Do not restyle, move or crop anything.';

/** The resolution tiers the Nano Banana 3 layer decomposition accepts. */
export const NANO_BANANA_LAYER_RESOLUTIONS = Object.freeze(['1K', '2K']);

/** One input image of the layer route: 20 MiB per the vendor documentation. */
export const NANO_BANANA_INPUT_MAX_BYTES = 20 * 1024 * 1024;

/**
 * Does this model id belong to the Nano Banana 3 family that can split a picture into layers?
 * @param {string|null|undefined} model
 * @returns {boolean}
 * @exports
 * @ai.hint pure
 */
export function isNanoBananaLayer(model) {
    return /(?:^|\/)(?:gemini-)?nano-banana-3(?:-ext)?$/i.test(String(model ?? '').trim());
}

/**
 * The model id APIMart takes for this Nano Banana 3 model: the vendor prefix is stripped and
 * the Ext alias is normalized.
 * @param {string|null|undefined} model
 * @returns {string}
 * @exports
 * @ai.hint pure
 */
export function nanoBananaApiModel(model) {
    const name = String(model ?? '').trim();
    if (/(?:^|\/)(?:gemini-)?nano-banana-3-ext$/i.test(name)) return 'gemini-nano-banana-3-ext';
    if (/(?:^|\/)(?:gemini-)?nano-banana-3$/i.test(name)) return NANO_BANANA_API_MODEL;
    return name || NANO_BANANA_API_MODEL;
}

/**
 * Is this model the Ext variant of Nano Banana 3? Ext has its own spelling of the SVG layer
 * task (`generation_type: "svg_layering"`, `aspect_ratio`) and refuses `task: "svg"`.
 * @param {string|null|undefined} model
 * @returns {boolean}
 * @exports
 * @ai.hint pure
 */
export function isNanoBananaExt(model) {
    return /-ext$/i.test(nanoBananaApiModel(model));
}

/**
 * The resolution of the Nano Banana 3 layer decomposition: only `1K` and `2K` are accepted;
 * `auto` and anything else are omitted (the vendor defaults to `2K`).
 * @param {string|null|undefined} value
 * @returns {'1K'|'2K'|null}
 * @exports
 * @ai.hint pure
 */
export function nanoBananaLayerResolution(value) {
    const token = String(value ?? '').trim().toUpperCase();
    return NANO_BANANA_LAYER_RESOLUTIONS.includes(token) ? token : null;
}

/**
 * A data URI for one picture, in the lowercase format name the gateway parses.
 * @param {Buffer} bytes
 * @param {string} mime
 * @returns {string}
 * @ai.hint pure
 */
function toDataUri(bytes, mime = 'image/png') {
    const format = String(mime).split('/').pop().toLowerCase().replace('jpeg', 'jpg');
    return `data:image/${format};base64,${Buffer.from(bytes).toString('base64')}`;
}

/**
 * Body for POST /images/generations in the Nano Banana 3 layer-decomposition mode.
 *
 * The mode requires `prompt`, takes the first image only, and rejects `background`,
 * `mask_url`, `task` and both search fields. `output_format` is `png`; `resolution` is
 * sent only for the two tiers the mode accepts.
 * @param {{ model?: string, source: { bytes: Buffer, mime?: string }, prompt?: string|null,
 *   size?: string|null }} options
 * @returns {object}
 * @exports
 * @ai.hint pure
 */
export function nanoBananaLayerDecompositionBody({
    model = NANO_BANANA_MODEL, source, prompt = null, size = 'auto',
} = {}) {
    if (!source?.bytes?.length) {
        throw new ApiError('The Nano Banana 3 layer decomposition needs exactly one input image.', { code: 'INVALID_REQUEST' });
    }
    const text = String(prompt ?? '').trim();
    if (!text) {
        throw new ApiError('The Nano Banana 3 layer decomposition needs a prompt.', { code: 'INVALID_REQUEST' });
    }
    const body = {
        model: nanoBananaApiModel(model),
        prompt: text,
        image_urls: [toDataUri(source.bytes, source.mime ?? 'image/png')],
        layer_decomposition: true,
        output_format: 'png',
    };
    const resolution = nanoBananaLayerResolution(size);
    if (resolution) body.resolution = resolution;
    return body;
}

/**
 * Body for POST /images/generations in the Nano Banana 3 multi-layer SVG mode.
 *
 * The official model takes `task: "svg"` and the shape in `size`; the Ext model takes
 * `generation_type: "svg_layering"` and the shape in `aspect_ratio` (`task: "svg"` is a 400
 * there). Both accept only `1K` and `2K` resolution, omit `background`, `mask_url`,
 * `media_resolution` and the search fields, and answer with the editable SVG first and a PNG
 * preview after it.
 * @param {{ model?: string, source: { bytes: Buffer, mime?: string }, prompt?: string|null,
 *   size?: string|null, resolution?: string|null }} options
 * @returns {object}
 * @exports
 * @ai.hint pure
 */
export function nanoBananaSvgBody({
    model = NANO_BANANA_MODEL, source, prompt = null, size = 'auto', resolution = null,
} = {}) {
    if (!source?.bytes?.length) {
        throw new ApiError('The Nano Banana 3 SVG layer creation needs an input image.', { code: 'INVALID_REQUEST' });
    }
    const text = String(prompt ?? '').trim();
    if (!text) {
        throw new ApiError('The Nano Banana 3 SVG layer creation needs a prompt.', { code: 'INVALID_REQUEST' });
    }
    const apiModel = nanoBananaApiModel(model);
    const ext = isNanoBananaExt(apiModel);
    const body = {
        model: apiModel,
        prompt: text,
        image_urls: [toDataUri(source.bytes, source.mime ?? 'image/png')],
    };
    if (ext) body.generation_type = 'svg_layering';
    else body.task = 'svg';

    const asked = String(size ?? '').trim();
    let ratio = null;
    if (/^\d+\s*:\s*\d+$/.test(asked)) {
        ratio = nearestNanoBananaRatio(asked.replace(/\s+/g, ''));
    } else {
        const frame = /^(\d+)\s*[xх*]\s*(\d+)$/i.exec(asked);
        if (frame) ratio = nearestNanoBananaRatio(`${Number(frame[1])}:${Number(frame[2])}`);
    }
    if (ratio && ratio !== 'auto') {
        if (ext) body.aspect_ratio = ratio;
        else body.size = ratio;
    }

    const tier = String(resolution ?? '').trim().toUpperCase();
    if (tier === '1K' || tier === '2K') body.resolution = tier;
    body.n = 1;
    return body;
}

/**
 * The rows of a task answer that carry pictures, in response order.
 * @param {object} result
 * @returns {object[]}
 * @ai.hint pure
 */
function resultRows(result) {
    const data = result?.data;
    if (Array.isArray(data?.result?.images)) return data.result.images;
    if (Array.isArray(data)) return data;
    if (Array.isArray(result?.result?.images)) return result.result.images;
    return [];
}

/**
 * Parse one `WxH` size token.
 * @param {unknown} value
 * @returns {{ width: number|null, height: number|null }}
 * @ai.hint pure
 */
function parseSize(value) {
    const match = /^(\d+)\s*[xх*]\s*(\d+)$/i.exec(String(value ?? '').trim());
    return match ? { width: Number(match[1]), height: Number(match[2]) } : { width: null, height: null };
}

/**
 * Flatten the pictures of an answer, keeping any aligned layer metadata.
 * @param {object} result
 * @returns {Array<{ kind: 'url'|'b64', value: string, name: string, description: string,
 *   background: string, size: { width: number|null, height: number|null } }>}
 * @ai.hint pure
 */
function taskPictures(result) {
    const out = [];
    for (const row of resultRows(result)) {
        if (!row || typeof row !== 'object') continue;
        const urls = Array.isArray(row.url) ? row.url : (typeof row.url === 'string' ? [row.url] : []);
        const b64s = Array.isArray(row.b64_json) ? row.b64_json : (typeof row.b64_json === 'string' ? [row.b64_json] : []);
        const values = [
            ...urls.filter((item) => typeof item === 'string' && item.trim()).map((value) => ({ kind: 'url', value })),
            ...b64s.filter((item) => typeof item === 'string' && item.trim()).map((value) => ({ kind: 'b64', value })),
        ];
        const aligned = Array.isArray(row.layers) && row.layers.length === values.length ? row.layers : null;
        const sizes = Array.isArray(row.sizes) ? row.sizes : [];
        const backgrounds = Array.isArray(row.backgrounds) ? row.backgrounds : [];
        for (const [index, source] of values.entries()) {
            const meta = aligned?.[index] ?? null;
            out.push({
                ...source,
                name: String(meta?.name ?? '').trim(),
                description: String(meta?.description ?? '').trim(),
                background: String(meta?.background ?? backgrounds[index] ?? '').trim(),
                size: parseSize(sizes[index]),
            });
        }
    }
    return out;
}

/**
 * The URL or data URL of one task picture.
 * @param {{ kind: 'url'|'b64', value: string }} source
 * @returns {string}
 * @ai.hint pure
 */
function sourceUrl(source) {
    return source.kind === 'b64' ? `data:image/png;base64,${source.value}` : String(source.value ?? '').trim();
}

/**
 * Read the ordered layers of a Nano Banana 3 answer: the first picture is the restored opaque
 * background, every following picture is a transparent PNG layer aligned to the same canvas.
 * @param {object} result
 * @param {{ coordinateFrame?: { width: number, height: number }|null }} [options]
 * @returns {{ base: { url: string, size: { width: number|null, height: number|null } }|null,
 *   layers: Array<{ index: number, z: number, name: string, description: string, url: string,
 *     size: { width: number|null, height: number|null }, background: string,
 *     box: object|null, aligned: boolean, text: null }>, ocr: object[] }}
 * @exports
 * @ai.hint pure
 */
export function parseNanoBananaLayers(result, { coordinateFrame = null } = {}) {
    const pictures = taskPictures(result);
    if (!pictures.length) return { base: null, layers: [], ocr: [] };
    const [basePicture, ...layerPictures] = pictures;
    const baseSize = basePicture.size.width && basePicture.size.height
        ? basePicture.size
        : (coordinateFrame?.width && coordinateFrame?.height
            ? { width: coordinateFrame.width, height: coordinateFrame.height }
            : { width: null, height: null });
    return {
        base: {
            url: sourceUrl(basePicture),
            size: baseSize,
        },
        layers: layerPictures.map((picture, index) => ({
            index: index + 1,
            z: index + 1,
            name: picture.name,
            description: picture.description,
            url: sourceUrl(picture),
            size: picture.size,
            background: picture.background || 'transparent',
            // The Nano Banana layers are full-canvas pictures aligned to the base; there is no
            // bounding box to place them by.
            box: null,
            aligned: true,
            text: null,
        })),
        ocr: [],
    };
}

/**
 * Split one picture into an opaque background and transparent full-canvas layers with
 * Gemini Nano Banana 3.
 * @param {{ channels: Array<{ call: Function, label?: string }>, source: { bytes: Buffer, mime?: string },
 *   model?: string, prompt?: string|null, size?: string|null,
 *   coordinateFrame?: { width: number, height: number }|null, signal?: AbortSignal,
 *   timeoutMs?: number, onPoll?: Function, onWarn?: Function, pollIntervalMs?: number|null }} options
 * @returns {Promise<{ base: object|null, layers: object[], ocr: object[], raw: object,
 *   taskId: string|null, host: string|null, model: string }>}
 * @exports
 * @ai.hint io
 */
export async function decomposeNanoBananaLayers({
    channels, source, model = NANO_BANANA_MODEL, prompt = NANO_BANANA_LAYER_PROMPT,
    size = 'auto', coordinateFrame = null, signal, timeoutMs, onPoll = null, onWarn = null,
    pollIntervalMs = null,
} = {}) {
    if (Buffer.byteLength(source?.bytes ?? '') > NANO_BANANA_INPUT_MAX_BYTES) {
        throw new ApiError(
            `The Nano Banana 3 decomposition input is larger than ${NANO_BANANA_INPUT_MAX_BYTES} bytes — shrink the image.`,
            { code: 'IMAGE_TOO_LARGE' },
        );
    }
    let inputSource = source;
    if (source?.bytes?.length && (isJxlBytes(source.bytes) || String(source.mime ?? '').toLowerCase() === 'image/jxl')) {
        const decoded = await jxlDecodePng(source.bytes);
        inputSource = { bytes: decoded.png, mime: 'image/png' };
    }
    const apiModel = nanoBananaApiModel(model);
    const body = nanoBananaLayerDecompositionBody({
        model: apiModel,
        source: inputSource,
        prompt: prompt ?? NANO_BANANA_LAYER_PROMPT,
        size,
    });
    const { raw, taskId, host } = await runTask({
        channels,
        model: apiModel,
        body,
        signal,
        timeoutMs,
        onPoll,
        onWarn,
        pollIntervalMs,
        what: 'The Nano Banana 3 layer decomposition',
        noResult: 'The Nano Banana 3 answer carries neither a task id nor a decomposition result.',
    });
    return { ...parseNanoBananaLayers(raw, { coordinateFrame }), raw, taskId, host, model: apiModel };
}

/**
 * Read the SVG document and its PNG preview out of a Nano Banana 3 SVG answer.
 *
 * The Ext model returns one `data.result.images[]` row with `svg_url`, `preview_url` and the
 * `url` array `[svg, preview]`; the official model returns the SVG first and the preview after
 * it. Both spellings are read, and a base64 answer is accepted as well.
 * @param {object} result
 * @returns {{ svg: string|null, preview: string|null }}
 * @exports
 * @ai.hint pure
 */
export function parseNanoBananaSvg(result) {
    const rows = resultRows(result);
    const pictures = [];
    const explicitSvg = [];
    const explicitPreview = [];
    for (const row of rows) {
        if (!row || typeof row !== 'object') continue;
        for (const key of ['svg_url', 'url_svg']) {
            if (typeof row[key] === 'string' && row[key].trim()) {
                explicitSvg.push({ kind: 'url', value: row[key].trim() });
            }
        }
        for (const key of ['preview_url', 'url_preview']) {
            if (typeof row[key] === 'string' && row[key].trim()) {
                explicitPreview.push({ kind: 'url', value: row[key].trim() });
            }
        }
        const urls = Array.isArray(row.url) ? row.url : (typeof row.url === 'string' ? [row.url] : []);
        const b64s = Array.isArray(row.b64_json) ? row.b64_json : (typeof row.b64_json === 'string' ? [row.b64_json] : []);
        for (const value of urls) {
            if (typeof value === 'string' && value.trim()) pictures.push({ kind: 'url', value: value.trim() });
        }
        for (const value of b64s) {
            if (typeof value === 'string' && value.trim()) pictures.push({ kind: 'b64', value: value.trim() });
        }
    }
    const looksSvg = (picture) => {
        if (picture.kind === 'b64') {
            try {
                return isSvgDocument(Buffer.from(picture.value, 'base64'));
            } catch {
                return false;
            }
        }
        return /^data:image\/svg\+xml/i.test(picture.value) || /\.svg(?:$|[?#])/i.test(picture.value);
    };
    const svg = explicitSvg[0] ?? pictures.find(looksSvg) ?? pictures[0] ?? null;
    if (!svg) return { svg: null, preview: null };
    const preview = explicitPreview[0]
        ?? pictures.find((picture) => picture !== svg && !looksSvg(picture))
        ?? null;
    const urlOf = (picture, mime) => (picture.kind === 'b64'
        ? `data:${mime};base64,${picture.value}`
        : picture.value);
    return {
        svg: urlOf(svg, 'image/svg+xml'),
        preview: preview ? urlOf(preview, 'image/png') : null,
    };
}

/**
 * Turn one picture into an editable multi-layer SVG document with Gemini Nano Banana 3.
 *
 * The official model names the mode `task: "svg"`; the Ext model names it
 * `generation_type: "svg_layering"`. The answer carries the SVG document and a PNG preview.
 * @param {{ channels: Array<{ call: Function, label?: string }>, source: { bytes: Buffer, mime?: string },
 *   model?: string, prompt?: string|null, size?: string|null, resolution?: string|null,
 *   signal?: AbortSignal, timeoutMs?: number, onPoll?: Function, onWarn?: Function,
 *   pollIntervalMs?: number|null }} options
 * @returns {Promise<{ svg: string, preview: string|null, raw: object, taskId: string|null,
 *   host: string|null, model: string }>}
 * @exports
 * @ai.hint io
 */
export async function decomposeNanoBananaSvg({
    channels, source, model = NANO_BANANA_MODEL, prompt = NANO_BANANA_SVG_PROMPT,
    size = 'auto', resolution = null, signal, timeoutMs, onPoll = null, onWarn = null,
    pollIntervalMs = null,
} = {}) {
    if (Buffer.byteLength(source?.bytes ?? '') > NANO_BANANA_INPUT_MAX_BYTES) {
        throw new ApiError(
            `The Nano Banana 3 SVG input is larger than ${NANO_BANANA_INPUT_MAX_BYTES} bytes — shrink the image.`,
            { code: 'IMAGE_TOO_LARGE' },
        );
    }
    let inputSource = source;
    if (source?.bytes?.length && (isJxlBytes(source.bytes) || String(source.mime ?? '').toLowerCase() === 'image/jxl')) {
        const decoded = await jxlDecodePng(source.bytes);
        inputSource = { bytes: decoded.png, mime: 'image/png' };
    }
    const apiModel = nanoBananaApiModel(model);
    const body = nanoBananaSvgBody({
        model: apiModel,
        source: inputSource,
        prompt: prompt ?? NANO_BANANA_SVG_PROMPT,
        size,
        resolution,
    });
    const { raw, taskId, host } = await runTask({
        channels,
        model: apiModel,
        body,
        signal,
        timeoutMs,
        onPoll,
        onWarn,
        pollIntervalMs,
        what: 'The Nano Banana 3 SVG layer creation',
        noResult: 'The Nano Banana 3 answer carries neither a task id nor an SVG document.',
    });
    const parsed = parseNanoBananaSvg(raw);
    if (!parsed.svg) {
        throw new ApiError('The Nano Banana 3 SVG answer carries no SVG document.', {
            code: 'INVALID_RESPONSE',
            details: { keys: Object.keys(raw ?? {}) },
        });
    }
    return { ...parsed, raw, taskId, host, model: apiModel };
}
