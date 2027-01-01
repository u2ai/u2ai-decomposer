/**
 * @file test/layers-jxl.test.js
 * @purpose The layer pack of the decomposer: native multi-layer JPEG XL, metadata in XMP,
 *          and a composite that matches the layers pixel for pixel.
 * @depends node:test, node:assert, image/layers-jxl, shared/media-jxl
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import path from 'node:path';
import os from 'node:os';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import sharp from 'sharp';

import { packLayersToJxl, layerBlendOf } from '../src/image/layers-jxl.js';
import { runResolve } from '../src/stages/resolve.js';
import {
    jxlDecode,
    jxlFrameDifference,
    jxlInfo,
    jxlXmp,
} from '@u2ai/shared/media-jxl';
import { decodeRgba } from '../src/image/raster.js';

/** A solid RGBA frame. */
function solid(width, height, r, g, b, a = 255) {
    const data = Buffer.alloc(width * height * 4);
    for (let i = 0; i < width * height; i++) {
        data[i * 4] = r;
        data[i * 4 + 1] = g;
        data[i * 4 + 2] = b;
        data[i * 4 + 3] = a;
    }
    return sharp(data, { raw: { width, height, channels: 4 } }).png().toBuffer();
}

test('a transparent layer blends and an opaque layer replaces', async () => {
    const transparent = await decodeRgba(await solid(4, 4, 200, 0, 0, 128));
    const opaque = await decodeRgba(await solid(4, 4, 0, 200, 0, 255));
    assert.equal(layerBlendOf(transparent), 'blend');
    assert.equal(layerBlendOf(opaque), 'replace');
});

test('the layers of a decomposition are packed into one lossless JPEG XL file', async () => {
    const root = await mkdtemp(path.join(os.tmpdir(), 'ai-decompose-jxl-'));
    try {
        const width = 40;
        const height = 30;
        const base = await solid(width, height, 90, 90, 90, 255);
        const red = await solid(10, 8, 220, 20, 20, 128);
        const blue = await solid(12, 10, 20, 20, 220, 200);
        await mkdir(path.join(root, 'layers'), { recursive: true });
        await writeFile(path.join(root, 'screen.png'), base);
        await writeFile(path.join(root, 'layers', '01-red.png'), red);
        await writeFile(path.join(root, 'layers', '02-blue.png'), blue);
        const result = await packLayersToJxl({
            root,
            outDir: '.',
            target: 'screen.png',
            layers: [
                { name: 'red', path: 'layers/01-red.png', box: { x: 4, y: 3, width: 10, height: 8 }, z: 1 },
                { name: 'blue', path: 'layers/02-blue.png', box: { x: 16, y: 10, width: 12, height: 10 }, z: 2 },
            ],
            engine: 'sharp',
        });
        assert.equal(result.fidelity, 'lossless');
        assert.equal(result.layers, 2);
        assert.equal(result.width, width);
        assert.equal(result.height, height);
        assert.ok(result.packedMaxError <= 1, `the packed composite differs by ${result.packedMaxError}`);
        assert.ok(result.packedSimilarity > 99.99);

        const packedPath = path.join(root, result.path);
        const bytes = await (await import('node:fs/promises')).readFile(packedPath);
        const info = await jxlInfo(bytes);
        assert.equal(info.width, width);
        assert.equal(info.height, height);
        const xmp = await jxlXmp(bytes);
        assert.equal(xmp.kind, 'u2ai-layers-jxl');
        assert.equal(xmp.layers.length, 2);
        assert.equal(xmp.layers[0].name, 'red');
        assert.equal(xmp.layers[0].blend, 'blend');
        assert.deepEqual(xmp.layers[1].box, { x: 16, y: 10, width: 12, height: 10 });

        const decoded = await jxlDecode(bytes);
        assert.equal(decoded.width, width);
        assert.equal(decoded.height, height);
        assert.equal(decoded.data.length, width * height * 4);
    } finally {
        await rm(root, { recursive: true, force: true });
    }
});

test('a single picture with no screens splits the reference itself in advanced mode', async () => {
    const root = await mkdtemp(path.join(os.tmpdir(), 'ai-decompose-jxl-ref-'));
    try {
        const width = 64;
        const height = 48;
        await writeFile(path.join(root, 'watch.png'), await solid(width, height, 40, 50, 60, 255));
        const calls = [];
        const roles = {
            resolve: () => ({ instructions: 'You are the director.' }),
            async run(name, params) {
                calls.push({ name, params });
                return {
                    status: 'completed',
                    data: {
                        assessment: 'one object',
                        layers: [
                            { name: 'strap', description: 'the strap', x: 8, y: 6, width: 20, height: 12 },
                            { name: 'dial', description: 'the dial', x: 30, y: 18, width: 16, height: 16 },
                        ],
                    },
                    text: '',
                    toolCalls: [],
                    usage: null,
                    error: null,
                };
            },
        };
        const state = {
            root,
            outDir: '.',
            workDir: 'decomposition',
            images: ['watch.png'],
            references: ['watch.png'],
            screens: [],
            screensFiles: [],
            decomposition: null,
            config: {
                model: 'vendor/vision',
                imageModel: 'vendor/painter',
                roles: {},
                image: { maxSide: 1536, maxMegapixels: 100 },
                limits: { maxImageBytes: 8 * 1024 * 1024 },
                raster: { engine: 'sharp' },
                tools: {},
                stages: { resolve: { enabled: true, layers: false, maxLayers: 32 } },
            },
            client: { images: null },
            roles,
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
        const saved = JSON.parse(await readFile(path.join(root, 'decomposition.json'), 'utf8'));
        assert.equal(saved.screens.length, 1, 'the reference becomes the screen of the split');
        assert.equal(saved.screens[0].subReference, 'watch.png');
        assert.equal(saved.layersTarget, 'watch.png');
        assert.equal(saved.layers.length, 2);
        assert.ok(saved.layerJxl, 'the layers are packed into one JPEG XL file');
        assert.equal(saved.layerJxl.fidelity, 'lossless');
        assert.ok(saved.layerJxl.packedMaxError <= 1);
        assert.ok(saved.layerJxl.sourceSimilarity > 99.9);
        const packed = await readFile(path.join(root, saved.layerJxl.path));
        const info = await jxlInfo(packed);
        assert.equal(info.width, width);
        assert.equal(info.height, height);
        assert.ok(calls.some((call) => call.name === 'director'));
    } finally {
        await rm(root, { recursive: true, force: true });
    }
});
