/**
 * @file test/gptimage.test.js
 * @purpose Tests of the future gpt-image-3 layer decomposition: the family names, the body,
 *          the full-canvas and boxed layers, the task route and the resolve integration.
 * @depends node:test, node:assert, openai/gptimage, stages/resolve
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import sharp from 'sharp';

import {
    GPT_IMAGE_3_FAMILY,
    GPT_IMAGE_3_MODEL,
    GPT_IMAGE_LAYER_PROMPT,
    decomposeGptImageLayers,
    gptImageApiModel,
    gptImageLayerDecompositionBody,
    isGptImage3Layer,
    parseGptImageLayers,
} from '../src/openai/gptimage.js';
import { resolveLayerSource, runResolve } from '../src/stages/resolve.js';
import { defaults, validateConfig } from '../src/config.js';

const PNG = await sharp({
    create: { width: 16, height: 12, channels: 4, background: { r: 10, g: 20, b: 30, alpha: 1 } },
}).png().toBuffer();

const dataUri = (bytes) => `data:image/png;base64,${bytes.toString('base64')}`;

const fakeChannel = (answer, calls = []) => ({
    label: 'fake-apimart',
    call: async (route, options = {}) => {
        calls.push({ path: route, body: options.body ?? null, method: options.method ?? 'POST' });
        if (route === 'images/generations') {
            return { code: 200, data: [{ status: 'submitted', task_id: 'task-gpt3-1' }] };
        }
        if (route.startsWith('tasks/')) return answer;
        throw new Error(`unexpected route: ${route}`);
    },
});

test('the gpt-image-3 family is recognized with both spellings and its API model is bare', () => {
    assert.ok(GPT_IMAGE_3_FAMILY.test('openai/gpt-image-3'));
    assert.equal(GPT_IMAGE_3_MODEL, 'openai/gpt-image-3');
    for (const name of ['openai/gpt-image-3', 'gpt-image-3', 'openai/gpt-image-3.0', 'gpt-image-3.0-sunburst']) {
        assert.equal(isGptImage3Layer(name), true, name);
    }
    for (const name of ['openai/gpt-image-2.6-sunburst', 'bytedance-seed/seedream-5-5', 'google/gemini-nano-banana-3', '']) {
        assert.equal(isGptImage3Layer(name), false, name || 'empty');
    }
    assert.equal(gptImageApiModel('openai/gpt-image-3'), 'gpt-image-3');
    assert.equal(gptImageApiModel('openai/gpt-image-3.0'), 'gpt-image-3.0');
    assert.equal(gptImageApiModel('gpt-image-3-sunburst'), 'gpt-image-3-sunburst');
});

test('the layer body asks for layer decomposition with a prompt and PNG output', () => {
    const body = gptImageLayerDecompositionBody({
        model: 'openai/gpt-image-3.0',
        source: { bytes: PNG, mime: 'image/png' },
        prompt: 'Separate the card and the badge',
        size: '1K',
    });
    assert.equal(body.model, 'gpt-image-3.0');
    assert.equal(body.layer_decomposition, true);
    assert.equal(body.output_format, 'png');
    assert.equal(body.resolution, '1K');
    assert.equal(body.prompt, 'Separate the card and the badge');
    assert.match(body.image_urls[0], /^data:image\/png;base64,/);
    for (const forbidden of ['background', 'task', 'mask_url', 'google_search']) {
        assert.equal(forbidden in body, false, `${forbidden} stays out`);
    }
    assert.throws(() => gptImageLayerDecompositionBody({ source: { bytes: PNG }, prompt: '   ' }), /prompt/);
    assert.throws(() => gptImageLayerDecompositionBody({ source: { bytes: Buffer.alloc(0) }, prompt: 'layers' }), /input image/);
    assert.equal(gptImageLayerDecompositionBody({ source: { bytes: PNG }, prompt: 'layers' }).resolution, undefined);
});

test('the answer is read as a base followed by full-canvas or boxed layers', () => {
    const aligned = {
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
                        { z_index: 1, name: 'card', description: 'the card' },
                        { z_index: 2, name: 'badge' },
                    ],
                }],
            },
        },
    };
    const parsed = parseGptImageLayers(aligned, { coordinateFrame: { width: 320, height: 240 } });
    assert.equal(parsed.base.url, dataUri(PNG));
    assert.equal(parsed.layers.length, 2);
    assert.equal(parsed.layers[0].name, 'card');
    assert.equal(parsed.layers[0].aligned, true);
    assert.equal(parsed.layers[0].box, null);
    assert.equal(parsed.layers[1].name, 'badge');

    const boxed = {
        data: {
            status: 'completed',
            result: {
                images: [{
                    url: [dataUri(PNG), dataUri(PNG)],
                    sizes: ['16x12', '8x6'],
                    layers: [
                        { z_index: 0 },
                        { z_index: 1, name: 'badge', bounding_box: { absolute: [2, 3, 10, 9] } },
                    ],
                }],
            },
        },
    };
    const withBox = parseGptImageLayers(boxed, { coordinateFrame: { width: 16, height: 12 } });
    assert.equal(withBox.layers[0].aligned, false);
    assert.deepEqual(withBox.layers[0].box, { x: 2, y: 3, width: 8, height: 6 });
});

test('the layer task sends the body and polls the same host', async () => {
    const calls = [];
    const channel = fakeChannel({
        code: 200,
        data: { status: 'completed', result: { images: [{ url: [dataUri(PNG), dataUri(PNG), dataUri(PNG)] }] } },
    }, calls);
    const answer = await decomposeGptImageLayers({
        channels: [channel],
        model: 'openai/gpt-image-3',
        source: { bytes: PNG, mime: 'image/png' },
        prompt: 'Separate the card and the badge',
        pollIntervalMs: 0,
    });
    assert.equal(calls.length, 2);
    assert.equal(calls[0].path, 'images/generations');
    assert.equal(calls[0].body.model, 'gpt-image-3');
    assert.equal(calls[0].body.layer_decomposition, true);
    assert.equal(calls[0].body.output_format, 'png');
    assert.equal(calls[1].path, 'tasks/task-gpt3-1');
    assert.equal(answer.taskId, 'task-gpt3-1');
    assert.equal(answer.layers.length, 2);
    assert.equal(answer.base.url, dataUri(PNG));
    assert.equal(answer.model, 'gpt-image-3');
});

test('the layer source recognizes gpt-image-3 and accepts the configured source', () => {
    assert.equal(resolveLayerSource({ imageModel: 'openai/gpt-image-3' }), 'gpt-image');
    assert.equal(resolveLayerSource({ imageModel: 'gpt-image-3.0' }), 'gpt-image');
    assert.equal(resolveLayerSource({ imageModel: 'vendor/painter' }), 'director');
    assert.equal(resolveLayerSource({
        config: { stages: { resolve: { layerSource: 'gpt-image' } } },
        imageModel: 'vendor/painter',
    }), 'gpt-image');
    assert.equal(resolveLayerSource({
        config: { stages: { resolve: { layerSource: 'director' } } },
        imageModel: 'openai/gpt-image-3',
    }), 'director');
    const config = structuredClone(defaults);
    config.stages.resolve.layerSource = 'gpt-image';
    assert.doesNotThrow(() => validateConfig(config));
});

test('resolve splits a screen with gpt-image-3 and writes the base and the layers', async () => {
    const root = await mkdtemp(path.join(os.tmpdir(), 'ai-decompose-gpt3-'));
    try {
        const width = 80;
        const height = 60;
        const base = await sharp({
            create: { width, height, channels: 4, background: { r: 100, g: 100, b: 100, alpha: 1 } },
        }).png().toBuffer();
        const layer = await sharp({
            create: { width, height, channels: 4, background: { r: 220, g: 20, b: 20, alpha: 0.5 } },
        }).png().toBuffer();
        const screen = await sharp({
            create: { width, height, channels: 4, background: { r: 100, g: 100, b: 100, alpha: 1 } },
        }).png().toBuffer();
        const rel = 'decomposition/screens/01-card.png';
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
                        ? { code: 200, data: [{ status: 'submitted', task_id: 'task-gpt3-1' }] }
                        : {
                            code: 200,
                            data: {
                                status: 'completed',
                                result: {
                                    images: [{
                                        url: [dataUri(base), dataUri(layer)],
                                        sizes: ['80x60', '80x60'],
                                        layers: [
                                            { z_index: 0, name: 'background' },
                                            { z_index: 1, name: 'card', description: 'the card' },
                                        ],
                                    }],
                                },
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
            screens: [{ name: 'card', source: 'reference.png', subReference: rel, subReferenceKind: 'crop' }],
            screensFiles: [{ rel, screen: 'card', kind: 'crop', source: 'reference.png', note: '' }],
            decomposition: { summary: 'one screen', screens: [], subReferences: [], notes: [] },
            config: {
                model: 'vendor/vision',
                imageModel: 'openai/gpt-image-3',
                roles: {},
                image: { maxSide: 1536, maxMegapixels: 100 },
                limits: { maxImageBytes: 8 * 1024 * 1024 },
                raster: { engine: 'sharp' },
                tools: {},
                stages: { resolve: { enabled: true, layers: false, maxLayers: 32, layerSize: 'auto' } },
            },
            client,
            roles: { resolve: () => ({ instructions: 'x' }), async run() { return { status: 'completed', data: {}, text: '' }; } },
            model: null,
            effort: null,
            imageModel: null,
            advanced: true,
            warnings: [],
            rectified: [],
            restored: [],
            overlapResolved: [],
        };
        await runResolve(state, () => {});
        assert.equal(bodies.length, 1);
        assert.equal(bodies[0].model, 'gpt-image-3');
        assert.equal(bodies[0].layer_decomposition, true);
        const saved = JSON.parse(await readFile(path.join(root, 'decomposition.json'), 'utf8'));
        assert.equal(saved.layers.length, 1);
        assert.equal(saved.layers[0].name, 'card');
        assert.equal(saved.layers[0].path, 'layers/01-card.png');
        assert.equal(saved.layerBase.path, 'layers/00-base.png');
        assert.deepEqual(saved.layerFrame, { width: 80, height: 60 });
        assert.equal(saved.layerResponse.path, 'layers/response.json');
        assert.equal(saved.layerResponse.route, 'gpt-image');
        assert.equal(saved.layerResponse.model, 'gpt-image-3');
        assert.equal(saved.layerResponse.taskId, 'task-gpt3-1');
        const response = JSON.parse(await readFile(path.join(root, 'layers', 'response.json'), 'utf8'));
        assert.equal(response.kind, 'u2ai-layer-decomposition-response');
        assert.equal(response.target, rel);
        assert.equal(response.response.data.result.images[0].layers[1].name, 'card');
        const written = await sharp(path.join(root, 'layers', '01-card.png')).metadata();
        assert.deepEqual([written.width, written.height], [80, 60]);
    } finally {
        await rm(root, { recursive: true, force: true });
    }
});
