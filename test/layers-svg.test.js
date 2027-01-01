/**
 * @file test/layers-svg.test.js
 * @purpose Tests of Gemini Nano Banana 3 multi-layer SVG output: the official `task: "svg"` and
 *          Ext `svg_layering` bodies, the answer parser, SVG layer splitting and the resolve
 *          integration that writes the SVG layers next to decomposition.json.
 * @depends node:test, node:assert, openai/nanobanana, image/layers-svg, stages/resolve
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import sharp from 'sharp';

import {
    NANO_BANANA_EXT_MODEL,
    decomposeNanoBananaSvg,
    isNanoBananaExt,
    nanoBananaSvgBody,
    parseNanoBananaSvg,
} from '../src/openai/nanobanana.js';
import { isSvgDocument, splitSvgLayers } from '../src/image/layers-svg.js';
import { runResolve } from '../src/stages/resolve.js';
import { defaults } from '../src/config/defaults.js';
import { validateConfig } from '../src/config/validate.js';
import { parseArgv } from '../src/cli.js';

const PNG = await sharp({
    create: { width: 16, height: 12, channels: 4, background: { r: 10, g: 20, b: 30, alpha: 1 } },
}).png().toBuffer();

const dataUri = (bytes, mime = 'image/png') => `data:${mime};base64,${bytes.toString('base64')}`;

const LAYERED_SVG = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="16" height="12" viewBox="0 0 16 12">
  <defs><linearGradient id="grad"><stop offset="0" stop-color="#fff"/></linearGradient></defs>
  <g id="background" inkscape:label="Background"><rect width="16" height="12" fill="url(#grad)"/></g>
  <g id="watch" inkscape:label="Watch" data-name="watch"><circle cx="8" cy="6" r="4" fill="#c33"/></g>
</svg>`;

const fakeChannel = (answer, calls = []) => ({
    label: 'fake-apimart',
    call: async (route, options = {}) => {
        calls.push({ path: route, body: options.body ?? null, method: options.method ?? 'POST' });
        if (route === 'images/generations') {
            return { code: 200, data: [{ status: 'submitted', task_id: 'task-svg-1' }] };
        }
        if (route.startsWith('tasks/')) return answer;
        throw new Error(`unexpected route: ${route}`);
    },
});

test('the SVG body uses task svg for the official model and svg_layering for Ext', () => {
    const official = nanoBananaSvgBody({
        model: 'google/gemini-nano-banana-3',
        source: { bytes: PNG, mime: 'image/png' },
        prompt: 'Make editable SVG layers',
        size: '16x12',
        resolution: '2K',
    });
    assert.equal(official.model, 'gemini-nano-banana-3');
    assert.equal(official.task, 'svg');
    assert.equal('generation_type' in official, false);
    assert.equal(official.size, '4:3');
    assert.equal(official.resolution, '2K');
    assert.equal(official.n, 1);
    assert.equal(official.output_format, undefined);
    assert.match(official.image_urls[0], /^data:image\/png;base64,/);
    for (const forbidden of ['background', 'mask_url', 'media_resolution', 'google_search', 'image_search', 'aistudio_only']) {
        assert.equal(forbidden in official, false, `${forbidden} must stay out of the SVG body`);
    }

    const ext = nanoBananaSvgBody({
        model: NANO_BANANA_EXT_MODEL,
        source: { bytes: PNG, mime: 'image/png' },
        prompt: 'Make editable SVG layers',
        size: '16:9',
        resolution: '1K',
    });
    assert.equal(ext.model, 'gemini-nano-banana-3-ext');
    assert.equal(ext.generation_type, 'svg_layering');
    assert.equal('task' in ext, false, 'task svg is a 400 for the Ext model');
    assert.equal(ext.aspect_ratio, '16:9');
    assert.equal('size' in ext, false);
    assert.equal(ext.resolution, '1K');
    assert.equal(isNanoBananaExt('google/gemini-nano-banana-3-ext'), true);
    assert.equal(isNanoBananaExt('google/gemini-nano-banana-3'), false);

    // Auto resolution is omitted; the vendor uses its own default (2K official, 1K Ext).
    const automatic = nanoBananaSvgBody({
        source: { bytes: PNG, mime: 'image/png' }, prompt: 'layers', size: 'auto', resolution: 'auto',
    });
    assert.equal('resolution' in automatic, false);
    assert.equal('size' in automatic, false);
    assert.throws(() => nanoBananaSvgBody({ source: { bytes: PNG }, prompt: '  ' }), /prompt/);
});

test('the SVG answer is read from explicit svg_url/preview_url or from the ordered url array', () => {
    const explicit = parseNanoBananaSvg({
        data: {
            status: 'completed',
            result: {
                images: [{
                    url: ['https://example.com/poster.svg?x=1', 'https://example.com/poster.png?x=1'],
                    svg_url: 'https://example.com/poster.svg',
                    preview_url: 'https://example.com/poster.png',
                }],
            },
        },
    });
    assert.equal(explicit.svg, 'https://example.com/poster.svg');
    assert.equal(explicit.preview, 'https://example.com/poster.png');

    const ordered = parseNanoBananaSvg({
        data: {
            status: 'completed',
            result: {
                images: [{
                    url: [
                        dataUri(Buffer.from(LAYERED_SVG), 'image/svg+xml'),
                        dataUri(PNG, 'image/png'),
                    ],
                }],
            },
        },
    });
    assert.match(ordered.svg, /^data:image\/svg\+xml;base64,/);
    assert.match(ordered.preview, /^data:image\/png;base64,/);

    const empty = parseNanoBananaSvg({ data: { status: 'completed', result: { images: [] } } });
    assert.deepEqual(empty, { svg: null, preview: null });
});

test('the SVG task sends the Nano Banana body and polls the same host', async () => {
    const calls = [];
    const channel = fakeChannel({
        code: 200,
        data: {
            status: 'completed',
            result: {
                images: [{
                    svg_url: dataUri(Buffer.from(LAYERED_SVG), 'image/svg+xml'),
                    preview_url: dataUri(PNG),
                }],
            },
        },
    }, calls);
    const answer = await decomposeNanoBananaSvg({
        channels: [channel],
        model: 'google/gemini-nano-banana-3',
        source: { bytes: PNG, mime: 'image/png' },
        prompt: 'Make editable SVG layers',
        size: '16x12',
        resolution: '2K',
        pollIntervalMs: 0,
    });
    assert.equal(calls.length, 2);
    assert.equal(calls[0].path, 'images/generations');
    assert.equal(calls[0].body.model, 'gemini-nano-banana-3');
    assert.equal(calls[0].body.task, 'svg');
    assert.equal(calls[0].body.resolution, '2K');
    assert.equal(calls[1].path, 'tasks/task-svg-1');
    assert.equal(answer.taskId, 'task-svg-1');
    assert.equal(answer.model, 'gemini-nano-banana-3');
    assert.match(answer.svg, /^data:image\/svg\+xml;base64,/);
    assert.match(answer.preview, /^data:image\/png;base64,/);
});

test('the layered SVG is split into one SVG document per top-level layer with shared defs', () => {
    assert.equal(isSvgDocument(Buffer.from(LAYERED_SVG)), true);
    assert.equal(isSvgDocument(PNG), false);
    const parsed = splitSvgLayers(LAYERED_SVG);
    assert.equal(parsed.layers.length, 2);
    assert.deepEqual(parsed.layers.map((layer) => layer.name), ['Background', 'Watch']);
    assert.deepEqual(parsed.layers.map((layer) => layer.id), ['background', 'watch']);
    for (const layer of parsed.layers) {
        assert.match(layer.svg, /^<\?xml/);
        assert.match(layer.svg, /<linearGradient id="grad">/);
        assert.match(layer.svg, /viewBox="0 0 16 12"/);
        assert.match(layer.svg, /<\/svg>$/);
    }
    assert.match(parsed.layers[0].svg, /<g id="background"/);
    assert.doesNotMatch(parsed.layers[0].svg, /<g id="watch"/);
    assert.match(parsed.layers[1].svg, /<g id="watch"/);

    // A document without top-level groups has no layers to cut: it stays one whole SVG.
    const flat = splitSvgLayers('<svg xmlns="http://www.w3.org/2000/svg"><defs><style>.a{fill:red}</style></defs></svg>');
    assert.deepEqual(flat.layers, []);
});

test('resolve splits a screen into SVG layers with Nano Banana 3', async () => {
    const root = await mkdtemp(path.join(os.tmpdir(), 'ai-decompose-svg-'));
    try {
        const width = 80;
        const height = 60;
        const screen = await sharp({
            create: { width, height, channels: 4, background: { r: 100, g: 100, b: 100, alpha: 1 } },
        }).png().toBuffer();
        const rel = 'decomposition/screens/01-watch.png';
        const abs = path.join(root, ...rel.split('/'));
        await mkdir(path.dirname(abs), { recursive: true });
        await writeFile(abs, screen);

        const layered = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">`
            + '<defs><clipPath id="clip"><rect width="80" height="60"/></clipPath></defs>'
            + '<g id="background" inkscape:label="Background"><rect width="80" height="60" fill="#646464"/></g>'
            + '<g id="watch" inkscape:label="Watch"><circle cx="40" cy="30" r="12" fill="#c33"/></g>'
            + '</svg>';
        const bodies = [];
        const client = {
            channels: () => [{
                label: 'fake-apimart',
                call: async (route, options = {}) => {
                    if (route === 'images/generations') bodies.push(options.body);
                    return route === 'images/generations'
                        ? { code: 200, data: [{ status: 'submitted', task_id: 'task-svg-1' }] }
                        : {
                            code: 200,
                            data: {
                                status: 'completed',
                                result: {
                                    images: [{
                                        url: [dataUri(Buffer.from(layered), 'image/svg+xml'), dataUri(screen, 'image/png')],
                                    }],
                                },
                            },
                        };
                },
            }],
        };
        const config = structuredClone(defaults);
        config.model = 'vendor/vision';
        config.imageModel = 'google/gemini-nano-banana-3';
        config.stages.resolve.layers = true;
        config.stages.resolve.layerFormat = 'svg';
        config.stages.resolve.layerSize = '1K';
        const state = {
            root,
            outDir: '.',
            workDir: 'decomposition',
            images: [rel],
            references: [rel],
            screens: [{ name: 'watch', source: 'reference.png', subReference: rel, subReferenceKind: 'crop' }],
            screensFiles: [{ rel, screen: 'watch', kind: 'crop', source: 'reference.png', note: '' }],
            decomposition: { summary: 'one screen', screens: [], subReferences: [], notes: [] },
            config,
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
        assert.equal(bodies[0].task, 'svg');
        assert.equal(bodies[0].resolution, '1K');
        assert.equal(bodies[0].size, '4:3');
        assert.equal(bodies[0].layer_decomposition, undefined);

        const saved = JSON.parse(await readFile(path.join(root, 'decomposition.json'), 'utf8'));
        assert.equal(saved.layerFormat, 'svg');
        assert.equal(saved.layerSvg.path, 'layers/00-layers.svg');
        assert.equal(saved.layerSvg.preview, 'layers/00-preview.png');
        assert.equal(saved.layerSvg.model, 'gemini-nano-banana-3');
        assert.equal(saved.layerSvg.response, 'layers/response.json');
        assert.equal(saved.layerResponse.path, 'layers/response.json');
        assert.equal(saved.layerResponse.route, 'nano-banana-svg');
        assert.equal(saved.layerResponse.taskId, 'task-svg-1');
        const response = JSON.parse(await readFile(path.join(root, 'layers', 'response.json'), 'utf8'));
        assert.equal(response.kind, 'u2ai-layer-decomposition-response');
        assert.equal(response.route, 'nano-banana-svg');
        assert.equal(response.response.data.status, 'completed');
        assert.equal(saved.layerSvg.layers.length, 2);
        assert.equal(saved.layers.length, 2);
        assert.equal(saved.layers[0].path, 'layers/01-background.svg');
        assert.equal(saved.layers[1].path, 'layers/02-watch.svg');
        assert.equal(saved.layers[0].format, 'svg');
        assert.equal(saved.layerJxl, undefined, 'the SVG layers are not packed into JXL');

        const whole = await readFile(path.join(root, 'layers', '00-layers.svg'), 'utf8');
        assert.match(whole, /<g id="watch"/);
        const preview = await sharp(path.join(root, 'layers', '00-preview.png')).metadata();
        assert.deepEqual([preview.width, preview.height], [width, height]);
        const first = await readFile(path.join(root, 'layers', '01-background.svg'), 'utf8');
        assert.match(first, /<clipPath id="clip">/);
        assert.match(first, /<g id="background"/);
        assert.doesNotMatch(first, /<g id="watch"/);
        const second = await readFile(path.join(root, 'layers', '02-watch.svg'), 'utf8');
        assert.match(second, /<g id="watch"/);
        assert.doesNotMatch(second, /<g id="background"/);
    } finally {
        await rm(root, { recursive: true, force: true });
    }
});

test('the layer format is validated and parsed from the CLI', () => {
    const config = structuredClone(defaults);
    assert.doesNotThrow(() => validateConfig(config));
    config.stages.resolve.layerFormat = 'svg';
    assert.doesNotThrow(() => validateConfig(config));
    config.stages.resolve.layerFormat = 'pdf';
    assert.throws(() => validateConfig(config), /layerFormat/);
    const opts = parseArgv(['-i', 'photo.png', '--advanced', '--layer-format', 'svg']);
    assert.equal(opts.layerFormat, 'svg');
});
