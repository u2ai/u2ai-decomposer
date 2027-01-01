/**
 * @file src/index.js
 * @module index
 * @purpose Barrel re-export: everything the CLI and the public API use.
 * @ai.hint keep
 */
export * from './openai/client.js';
export * from '@u2ai/shared/openai-errors';
export * from '@u2ai/shared/openai-responses';
export * from './openai/images.js';
export * from './openai/seedream.js';
export * from './openai/nanobanana.js';
export * from '@u2ai/shared/openai-fallback';
export * from '@u2ai/shared/openai-chat';
export * from './config.js';
export * from './image/raster.js';
export * from './image/layers-jxl.js';
export * from './image/magick.js';
export * from './image/magick-cli.js';
export * from './image/magick-docs.js';
export * from './image/skew.js';
export * from './image/distort.js';
export * from './image/angles.js';
export * from './image/matrix.js';
export * from './image/rectify.js';
export * from './image/crop.js';
export * from './image/padding.js';
export * from './image/sizing.js';
export * from '@u2ai/shared/model';
export * from './roles/index.js';
export * from './agent/tools.js';
export * from './agent/tool-specs.js';
export * from './agent/cli-family.js';
export * from './agent/mcp.js';
export * from './agent/skills.js';
export * from './agent/schemas.js';
export * from './agent/decomposition.js';
export * from '@u2ai/shared/agent-paths-words';
export * from './shared/pipeline.js';
export * from '@u2ai/shared/house';
export * from './shared/scratch.js';

// --- the shared memory, the protocol, the worker and the ramdisk of the house -------------
export * from '@u2ai/shared/shared';
export * from '@u2ai/shared/protocol';
export * from '@u2ai/shared/worker';
export * from '@u2ai/shared/tools';
export * from '@u2ai/shared/ramdisk';
export * from '@u2ai/shared/code-mode';
export * from '@u2ai/shared/code-libraries';
export * from '@u2ai/shared/agent-code-mode';
export * from './stages/index.js';
export * from './stages/plan.js';
export * from './stages/reception.js';
export * from './stages/extension.js';
export * from './stages/decompose.js';
export * from './stages/decompose-screens.js';
export * from './stages/rectify.js';
export * from './stages/restore-plan.js';
export * from './stages/reconstruct.js';
export * from './stages/overlap.js';
export * from './stages/resolve.js';
export * from './stages/publish.js';
