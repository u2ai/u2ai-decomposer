/**
 * @file test/nanobanana.test.js
 * @purpose Tests of Gemini Nano Banana 3 layer decomposition: the body, the ordered
 *          full-canvas layers, the task route and the resolve integration with JXL packing.
 * @depends node:test, node:assert, openai/nanobanana, stages/resolve
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import sharp from 'sharp';

import {
    NANO_BANANA_LAYER_PROMPT,
    decomposeNanoBananaLayers,
    isNanoBananaLayer,
    nanoBananaApiModel,
    nanoBananaLayerDecompositionBody,
    nanoBananaLayerResolution,
    parseNanoBananaLayers,
} from '../src/openai/nanobanana.js';
import { resolveLayerSource } from '../src/stages/resolve.js';
import { runResolve } from '../src/stages/resolve.js';
import { jxlDecode, jxlFrameDifference, jxlInfo, jxlXmp } from '@u2ai/shared/media-jxl';

const PNG = await sharp({
    create: { width: 16, height: 12, channels: 4, background: { r: 10, g: 20, b: 30, alpha: 1 } },
}).png().toBuffer();

const dataUri = (bytes) => `data:image/png;base64,${bytes.toString('base64')}`;

/** A channel that answers the task route and records the request body. */
const fakeChannel = (answer, calls = []) => ({
    label: 'fake-apimart',
    call: async (route, options = {}) => {
        calls.push({ path: route, body: options.body ?? null, method: options.method ?? 'POST' });
        if (route === 'images/generations') {
            return { code: 200, data: [{ status: 'submitted', task_id: 'task-nano-1' }] };
        }
        if (route.startsWith('tasks/')) return answer;
        throw new Error(`unexpected route: ${route}`);
    },
});

test('the Nano Banana 3 family is recognized and its API model is bare', () => {
    assert.equal(isNanoBananaLayer('google/gemini-nano-banana-3'), true);
    assert.equal(isNanoBananaLayer('gemini-nano-banana-3'), true);
    assert.equal(isNanoBananaLayer('nano-banana-3-ext'), true);
    assert.equal(isNanoBananaLayer('bytedance-seed/seedream-5-5'), false);
    assert.equal(nanoBananaApiModel('google/gemini-nano-banana-3'), 'gemini-nano-banana-3');
    assert.equal(nanoBananaApiModel('google/gemini-nano-banana-3-ext'), 'gemini-nano-banana-3-ext');
    assert.equal(nanoBananaApiModel('nano-banana-3-ext'), 'gemini-nano-banana-3-ext');
});

test('the layer body has the required prompt, png output and no forbidden fields', () => {
    const body = nanoBananaLayerDecompositionBody({
        model: 'google/gemini-nano-banana-3',
        source: { bytes: PNG, mime: 'image/png' },
        prompt: 'Separate the watch and the strap into layers',
    });
    assert.equal(body.model, 'gemini-nano-banana-3');
    assert.equal(body.layer_decomposition, true);
    assert.equal(body.prompt, 'Separate the watch and the strap into layers');
    assert.equal(body.output_format, 'png');
    assert.match(body.image_urls[0], /^data:image\/png;base64,/);
    for (const forbidden of ['background', 'task', 'mask_url', 'google_search', 'google_image_search', 'n', 'layer_decomposition_options']) {
        assert.equal(forbidden in body, false, `${forbidden} must stay out of the layer decomposition body`);
    }
    assert.equal('resolution' in body, false, 'auto omits the resolution so the vendor uses its 2K default');
    assert.throws(() => nanoBananaLayerDecompositionBody({
        source: { bytes: PNG }, prompt: '   ',
    }), /prompt/);
    assert.throws(() => nanoBananaLayerDecompositionBody({
        source: { bytes: Buffer.alloc(0) }, prompt: 'layers',
    }), /input image/);
});

test('only 1K and 2K resolutions are sent; other values are omitted', () => {
    assert.equal(nanoBananaLayerResolution('1K'), '1K');
    assert.equal(nanoBananaLayerResolution('2k'), '2K');
    assert.equal(nanoBananaLayerResolution('auto'), null);
    assert.equal(nanoBananaLayerResolution('4K'), null);
    const body = nanoBananaLayerDecompositionBody({
        source: { bytes: PNG }, prompt: 'layers', size: '1K',
    });
    assert.equal(body.resolution, '1K');
});

test('the answer is read as an opaque base followed by aligned transparent layers', () => {
    const answer = {
        code: 200,
        data: {
            status: 'completed',
            result: {
                images: [{
                    url: [dataUri(PNG), dataUri(PNG), dataUri(PNG)],
                    sizes: ['16x12', '16x12', '16x12'],
                    backgrounds: ['opaque', 'transparent', 'transparent'],
                    layers: [
                        { z_index: 0, name: 'background' },
                        { z_index: 1, name: 'watch', description: 'the wrist watch' },
                        { z_index: 2, name: 'strap' },
                    ],
                }],
            },
        },
    };
    const parsed = parseNanoBananaLayers(answer, { coordinateFrame: { width: 320, height: 240 } });
    assert.equal(parsed.base.url, dataUri(PNG));
    assert.deepEqual(parsed.layers.length, 2);
    assert.equal(parsed.layers[0].name, 'watch');
    assert.equal(parsed.layers[0].description, 'the wrist watch');
    assert.equal(parsed.layers[0].z, 1);
    assert.equal(parsed.layers[0].aligned, true);
    assert.equal(parsed.layers[0].box, null, 'Nano Banana layers are aligned full-canvas pictures');
    assert.equal(parsed.layers[1].name, 'strap');
    assert.equal(parsed.layers[1].z, 2);

    // A gateway may return one row per picture as well: the order across rows is kept.
    const rows = {
        data: {
            status: 'completed',
            result: { images: [
                { url: [dataUri(PNG)] },
                { url: [dataUri(PNG)] },
            ] },
        },
    };
    const flat = parseNanoBananaLayers(rows);
    assert.ok(flat.base);
    assert.equal(flat.layers.length, 1);
});

test('the layer task sends the Nano Banana body and polls the same host', async () => {
    const calls = [];
    const channel = fakeChannel({
        code: 200,
        data: {
            status: 'completed',
            result: { images: [{ url: [dataUri(PNG), dataUri(PNG), dataUri(PNG)] }] },
        },
    }, calls);
    const answer = await decomposeNanoBananaLayers({
        channels: [channel],
        model: 'google/gemini-nano-banana-3',
        source: { bytes: PNG, mime: 'image/png' },
        prompt: 'Separate the watch and the strap',
        size: '2K',
        pollIntervalMs: 0,
    });
    assert.equal(calls.length, 2);
    assert.equal(calls[0].path, 'images/generations');
    assert.equal(calls[0].body.model, 'gemini-nano-banana-3');
    assert.equal(calls[0].body.layer_decomposition, true);
    assert.equal(calls[0].body.resolution, '2K');
    assert.equal(calls[1].path, 'tasks/task-nano-1');
    assert.equal(answer.taskId, 'task-nano-1');
    assert.equal(answer.layers.length, 2);
    assert.equal(answer.base.url, dataUri(PNG));
});

test('the layer source picks Nano Banana 3 when the image model is one', () => {
    assert.equal(resolveLayerSource({ imageModel: 'google/gemini-nano-banana-3' }), 'nano-banana');
    assert.equal(resolveLayerSource({ imageModel: 'gemini-nano-banana-3' }), 'nano-banana');
    assert.equal(resolveLayerSource({
        config: { stages: { resolve: { layerSource: 'nano-banana' } } },
        imageModel: 'vendor/painter',
    }), 'nano-banana');
    assert.equal(resolveLayerSource({ imageModel: 'nano-banana-2' }), 'director');
});

test('resolve splits a screen with Nano Banana 3 and packs the aligned layers into JXL', async () => {
    const root = await mkdtemp(path.join(os.tmpdir(), 'ai-decompose-nano-'));
    try {
        const width = 80;
        const height = 60;
        const base = await sharp({
            create: { width, height, channels: 4, background: { r: 100, g: 100, b: 100, alpha: 1 } },
        }).png().toBuffer();
        const patch = async (r, g, b, a, left, top, w, h) => {
            const layer = Buffer.alloc(width * height * 4);
            for (let y = top; y < top + h; y++) {
                for (let x = left; x < left + w; x++) {
                    const at = (y * width + x) * 4;
                    layer[at] = r; layer[at + 1] = g; layer[at + 2] = b; layer[at + 3] = a;
                }
            }
            return await sharp(layer, { raw: { width, height, channels: 4 } }).png().toBuffer();
        };
        const one = await patch(220, 20, 20, 128, 10, 10, 20, 15);
        const two = await patch(20, 20, 220, 200, 40, 25, 24, 20);
        const screen = await sharp({
            create: { width, height, channels: 4, background: { r: 100, g: 100, b: 100, alpha: 1 } },
        }).png().toBuffer();
        const rel = 'decomposition/screens/01-watch.png';
        const abs = path.join(root, ...rel.split('/'));
        await mkdir(path.dirname(abs), { recursive: true });
        await writeFile(abs, screen);

        const bodies = [];
        const client = {
            channels: () => [{
                label: 'fake-apimart',
                call: async (route, options = {}) => {
                    if (route === 'images/generations') bodies.push(options.body);
                    return route === 'images/generations'
                        ? { code: 200, data: [{ status: 'submitted', task_id: 'task-nano-1' }] }
                        : {
                            code: 200,
                            data: {
                                status: 'completed',
                                result: { images: [{ url: [dataUri(base), dataUri(one), dataUri(two)] }] },
                            },
                        };
                },
            }],
        };
        const state = {
            root,
            outDir: '.',
            workDir: 'decomposition',
            images: [rel],
            references: [rel],
            screens: [{ name: 'watch', source: 'reference.png', subReference: rel, subReferenceKind: 'crop' }],
            screensFiles: [{ rel, screen: 'watch', kind: 'crop', source: 'reference.png', note: '' }],
            decomposition: { summary: 'one screen', screens: [], subReferences: [], notes: [] },
            config: {
                model: 'vendor/vision',
                imageModel: 'google/gemini-nano-banana-3',
                roles: {},
                image: { maxSide: 1536, maxMegapixels: 100 },
                limits: { maxImageBytes: 8 * 1024 * 1024 },
                raster: { engine: 'sharp' },
                tools: {},
                stages: { resolve: { enabled: true, layers: false, maxLayers: 32, layerSize: '1K' } },
            },
            client,
            roles: { resolve: () => ({ instructions: 'x' }), run: async () => { throw new Error('director must not be called'); } },
            model: null,
            effort: null,
            imageModel: 'google/gemini-nano-banana-3',
            advanced: true,
            warnings: [],
            rectified: [],
            restored: [],
            overlapResolved: [],
        };
        await runResolve(state, () => {});
        assert.equal(bodies.length, 1);
        assert.equal(bodies[0].model, 'gemini-nano-banana-3');
        assert.equal(bodies[0].layer_decomposition, true);
        assert.equal(bodies[0].output_format, 'png');
        assert.equal(bodies[0].resolution, '1K');
        assert.match(bodies[0].prompt, /layer/i);
        assert.equal('background' in bodies[0], false);

        const saved = JSON.parse(await readFile(path.join(root, 'decomposition.json'), 'utf8'));
        assert.equal(saved.layers.length, 2);
        assert.equal(saved.layers[0].path, 'layers/01-layer-1.png');
        assert.equal(saved.layers[1].path, 'layers/02-layer-2.png');
        assert.deepEqual(saved.layers[0].box, { x: 0, y: 0, width, height });
        assert.equal(saved.layerBase.path, 'layers/00-base.png');
        assert.deepEqual(saved.layerFrame, { width, height });
        assert.equal(saved.layerResponse.path, 'layers/response.json');
        assert.equal(saved.layerResponse.route, 'nano-banana');
        assert.equal(saved.layerResponse.model, 'gemini-nano-banana-3');
        assert.equal(saved.layerResponse.taskId, 'task-nano-1');
        const response = JSON.parse(await readFile(path.join(root, 'layers', 'response.json'), 'utf8'));
        assert.equal(response.kind, 'u2ai-layer-decomposition-response');
        assert.equal(response.route, 'nano-banana');
        assert.equal(response.response.data.status, 'completed');
        assert.equal(response.response.data.result.images[0].url.length, 3);
        assert.ok(saved.layerJxl, 'the layers are packed into JPEG XL');
        assert.ok(saved.layerJxl.packedMaxError <= 1);
        assert.ok(saved.layerJxl.packedSimilarity > 99.99);

        const packed = await readFile(path.join(root, saved.layerJxl.path));
        const info = await jxlInfo(packed);
        assert.equal(info.width, width);
        assert.equal(info.height, height);
        const xmp = await jxlXmp(packed);
        assert.equal(xmp.kind, 'u2ai-layers-jxl');
        assert.equal(xmp.layers.length, 2);
        const decoded = await jxlDecode(packed);
        assert.equal(decoded.width, width);
        assert.equal(decoded.height, height);
        assert.equal(jxlFrameDifference(decoded, decoded).maxError, 0);
    } finally {
        await rm(root, { recursive: true, force: true });
    }
});
