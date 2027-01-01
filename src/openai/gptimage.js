/**
 * @file src/openai/gptimage.js
 * @module openai/gptimage
 * @purpose API layer for the future gpt-image-3 layer decomposition: the model family, the
 *          request body, the task runner and the ordered base + transparent PNG layers.
 *
 *   The house does not hold the card of `gpt-image-3` (or `gpt-image-3.0`) yet. If the
 *   vendor gives the model the same `layer_decomposition` mode as the Nano Banana and the
 *   Seedream, this module is the route: it asks the images route for the decomposition and
 *   reads the answer defensively — the first picture is the base, every following picture
 *   is a layer. A layer may be full-canvas aligned (no box) or carry a bounding box in
 *   the base frame; both shapes are understood.
 *
 * @depends openai/errors, openai/seedream, shared/media-jxl
 * @usedBy stages/resolve
 * @exports GPT_IMAGE_3_MODEL, GPT_IMAGE_3_FAMILY, GPT_IMAGE_LAYER_PROMPT,
 *   GPT_IMAGE_INPUT_MAX_BYTES, isGptImage3Layer, gptImageApiModel,
 *   gptImageLayerDecompositionBody, parseGptImageLayers, decomposeGptImageLayers
 * @ai.tags images, gpt-image, decomposition, layers
 * @ai.hint io
 */

import { ApiError } from '@u2ai/shared/openai-errors';
import { isJxlBytes, jxlDecodePng } from '@u2ai/shared/media-jxl';
import { normalizeLayerBox, runTask } from './seedream.js';

/** Canonical model id of the future gpt-image-3 family in the house. */
export const GPT_IMAGE_3_MODEL = 'openai/gpt-image-3';

/** The family: `gpt-image-3`, `gpt-image-3.0` and their variants (`-sunburst`, …). */
export const GPT_IMAGE_3_FAMILY = /^(?:openai\/)?gpt-image-3(?:\.0)?(?:-|$)/i;

/** The default prompt of a gpt-image-3 layer split. */
export const GPT_IMAGE_LAYER_PROMPT = 'Decompose this image into layers: keep the complete opaque background as the first image, '
    + 'then put every distinct foreground object or element on its own transparent PNG layer aligned to the original canvas, '
    + 'in bottom-to-top order. Do not restyle, move, crop or redraw anything: keep the original pixels, positions and proportions.';

/** One input image of the layer route: 20 MiB, the same conservative ceiling as the other layer route. */
export const GPT_IMAGE_INPUT_MAX_BYTES = 20 * 1024 * 1024;

/**
 * Does this model id belong to the gpt-image-3 family that may split a picture into layers?
 * @param {string|null|undefined} model
 * @returns {boolean}
 * @exports
 * @ai.hint pure
 */
export function isGptImage3Layer(model) {
    return GPT_IMAGE_3_FAMILY.test(String(model ?? '').trim());
}

/**
 * The model id the layer route sends: the vendor prefix is stripped (the layer hosts
 * publish the model under its bare name), the version and the variant are kept.
 * @param {string|null|undefined} model
 * @returns {string}
 * @exports
 * @ai.hint pure
 */
export function gptImageApiModel(model) {
    const name = String(model ?? '').trim();
    if (!name) return 'gpt-image-3';
    return name.replace(/^openai\//i, '');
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
 * Body for POST /images/generations in the gpt-image-3 layer-decomposition mode.
 *
 * The body follows the layer route of the house: one source in `image_urls`,
 * `layer_decomposition: true`, PNG output and the prompt. The mode refuses a background,
 * so the field is never present.
 * @param {{ model?: string, source: { bytes: Buffer, mime?: string }, prompt?: string|null,
 *   size?: string|null }} options
 * @returns {object}
 * @exports
 * @ai.hint pure
 */
export function gptImageLayerDecompositionBody({
    model = GPT_IMAGE_3_MODEL, source, prompt = null, size = 'auto',
} = {}) {
    if (!source?.bytes?.length) {
        throw new ApiError('The gpt-image-3 layer decomposition needs exactly one input image.', { code: 'INVALID_REQUEST' });
    }
    const text = String(prompt ?? '').trim();
    if (!text) {
        throw new ApiError('The gpt-image-3 layer decomposition needs a prompt.', { code: 'INVALID_REQUEST' });
    }
    const body = {
        model: gptImageApiModel(model),
        prompt: text,
        image_urls: [toDataUri(source.bytes, source.mime ?? 'image/png')],
        layer_decomposition: true,
        output_format: 'png',
    };
    const asked = String(size ?? '').trim();
    if (asked && asked.toLowerCase() !== 'auto') {
        if (/^\d+\s*[xх*]\s*\d+$/i.test(asked)) body.size = asked.replace(/\s+/g, '').toLowerCase();
        else body.resolution = asked.toUpperCase();
    }
    return body;
}

/**
 * The rows of an answer that carry pictures: `data.result.images[]` of a task answer and
 * `data[]` of a synchronous one.
 * @param {object} result
 * @returns {object[]}
 * @ai.hint pure
 */
function resultRows(result) {
    const rows = [];
    const data = result?.data;
    if (Array.isArray(data?.result?.images)) rows.push(...data.result.images);
    if (Array.isArray(data)) rows.push(...data);
    if (!rows.length && Array.isArray(result?.result?.images)) rows.push(...result.result.images);
    return rows;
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
 * Flatten the pictures of an answer, keeping the layer metadata (name, box, background).
 * @param {object} result
 * @returns {Array<{ kind: 'url'|'b64', value: string, name: string, description: string,
 *   background: string, size: { width: number|null, height: number|null }, box: object|null }>}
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
                box: meta?.bounding_box ?? null,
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
 * Read the ordered layers of a gpt-image-3 answer.
 *
 * The first picture is the base; every following picture is a transparent layer. A layer
 * that carries a `bounding_box` is placed by that box; a layer without one is treated as
 * aligned to the canvas of the base (the same shape as the Nano Banana 3 route).
 * @param {object} result
 * @param {{ coordinateFrame?: { width: number, height: number }|null }} [options]
 * @returns {{ base: { url: string, size: { width: number|null, height: number|null } }|null,
 *   layers: Array<{ index: number, z: number, name: string, description: string, url: string,
 *     size: { width: number|null, height: number|null }, background: string,
 *     box: object|null, aligned: boolean, text: null }>, ocr: object[] }}
 * @exports
 * @ai.hint pure
 */
export function parseGptImageLayers(result, { coordinateFrame = null } = {}) {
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
        layers: layerPictures.map((picture, index) => {
            const box = picture.box ? normalizeLayerBox(picture.box, baseSize) : null;
            return {
                index: index + 1,
                z: index + 1,
                name: picture.name,
                description: picture.description,
                url: sourceUrl(picture),
                size: picture.size,
                background: picture.background || 'transparent',
                box,
                aligned: !box,
                text: null,
            };
        }),
        ocr: [],
    };
}

/**
 * Split one picture into an opaque background and transparent layers with gpt-image-3.
 * @param {{ channels: Array<{ call: Function, label?: string }>, source: { bytes: Buffer, mime?: string },
 *   model?: string, prompt?: string|null, size?: string|null,
 *   coordinateFrame?: { width: number, height: number }|null, signal?: AbortSignal,
 *   timeoutMs?: number, onPoll?: Function, onWarn?: Function, pollIntervalMs?: number|null }} options
 * @returns {Promise<{ base: object|null, layers: object[], ocr: object[], raw: object,
 *   taskId: string|null, host: string|null, model: string }>}
 * @exports
 * @ai.hint io
 */
export async function decomposeGptImageLayers({
    channels, source, model = GPT_IMAGE_3_MODEL, prompt = GPT_IMAGE_LAYER_PROMPT,
    size = 'auto', coordinateFrame = null, signal, timeoutMs, onPoll = null, onWarn = null,
    pollIntervalMs = null,
} = {}) {
    if (Buffer.byteLength(source?.bytes ?? '') > GPT_IMAGE_INPUT_MAX_BYTES) {
        throw new ApiError(
            `The gpt-image-3 decomposition input is larger than ${GPT_IMAGE_INPUT_MAX_BYTES} bytes — shrink the image.`,
            { code: 'IMAGE_TOO_LARGE' },
        );
    }
    let inputSource = source;
    if (source?.bytes?.length && (isJxlBytes(source.bytes) || String(source.mime ?? '').toLowerCase() === 'image/jxl')) {
        const decoded = await jxlDecodePng(source.bytes);
        inputSource = { bytes: decoded.png, mime: 'image/png' };
    }
    const apiModel = gptImageApiModel(model);
    const body = gptImageLayerDecompositionBody({
        model: apiModel,
        source: inputSource,
        prompt: prompt ?? GPT_IMAGE_LAYER_PROMPT,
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
        what: 'The gpt-image-3 layer decomposition',
        noResult: 'The gpt-image-3 answer carries neither a task id nor a decomposition result.',
    });
    return { ...parseGptImageLayers(raw, { coordinateFrame }), raw, taskId, host, model: apiModel };
}
