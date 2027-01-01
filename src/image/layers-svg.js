/**
 * @file src/image/layers-svg.js
 * @module image/layers-svg
 * @purpose Read a multi-layer SVG document: find its top-level layer groups and cut every layer
 *          into an SVG document of its own, keeping the root frame and the shared defs.
 *
 *   Gemini Nano Banana 3 answers its SVG task with one editable multi-layer SVG. The layers of
 *   that document are the top-level groups of the root `<svg>` (`<g id="…">` with an Inkscape
 *   label, a data name or an aria label). The shared definitions (defs, style, gradients, clip
 *   paths, masks, filters) belong to every layer, while each layer keeps its own markup.
 *
 * @depends node:buffer
 * @usedBy stages/resolve
 * @exports isSvgDocument, splitSvgLayers
 * @ai.tags image, layers, svg, decomposition
 * @ai.hint pure
 */

/** Root-level elements that belong to every layer of the document. */
const SHARED_TAGS = new Set([
    'defs', 'style', 'clippath', 'mask', 'lineargradient', 'radialgradient', 'pattern',
    'filter', 'metadata', 'title', 'desc', 'symbol', 'script', 'foreignobject',
]);

/**
 * Does the buffer hold an SVG document?
 * @param {Buffer|Uint8Array|string|null|undefined} bytes
 * @returns {boolean}
 * @exports
 * @ai.hint pure
 */
export function isSvgDocument(bytes) {
    const text = Buffer.isBuffer(bytes) || bytes instanceof Uint8Array
        ? Buffer.from(bytes).subarray(0, 2048).toString('utf8')
        : String(bytes ?? '');
    const head = text.replace(/^\uFEFF/, '').trimStart();
    if (!head.startsWith('<')) return false;
    if (/^<svg[\s>]/i.test(head)) return true;
    return /^<\?xml/i.test(head) && /<svg[\s>]/i.test(text);
}

/**
 * The index of the `>` that closes the tag opened at `from`, respecting quoted attribute values.
 * @param {string} text
 * @param {number} from
 * @returns {number}
 * @ai.hint pure
 */
function tagEnd(text, from) {
    let quote = null;
    for (let index = from + 1; index < text.length; index++) {
        const char = text[index];
        if (quote) {
            if (char === quote) quote = null;
            continue;
        }
        if (char === '"' || char === "'") quote = char;
        else if (char === '>') return index;
    }
    return -1;
}

/**
 * Parse the attributes of an opening tag.
 * @param {string} open
 * @returns {Record<string, string>}
 * @ai.hint pure
 */
function attributesOf(open) {
    const attributes = {};
    const re = /([\w:.-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+))/g;
    let match = re.exec(open);
    while (match) {
        attributes[match[1]] = match[2] ?? match[3] ?? match[4] ?? '';
        match = re.exec(open);
    }
    return attributes;
}

/**
 * Extract one element that starts at `start`, counting nested elements of the same name.
 * @param {string} text
 * @param {number} start
 * @returns {{ name: string, start: number, end: number, open: string, markup: string }|null}
 * @ai.hint pure
 */
function elementAt(text, start) {
    const endOpen = tagEnd(text, start);
    if (endOpen < 0) return null;
    const open = text.slice(start, endOpen + 1);
    const nameMatch = /^<\s*([a-zA-Z][\w:-]*)/.exec(open);
    if (!nameMatch) return null;
    const name = nameMatch[1];
    if (/\/\s*>$/.test(open)) {
        return { name, start, end: endOpen + 1, open, markup: open };
    }
    let depth = 1;
    let cursor = endOpen + 1;
    while (cursor < text.length) {
        const openAt = text.indexOf('<', cursor);
        if (openAt < 0) return null;
        if (text.startsWith('<!--', openAt)) {
            const close = text.indexOf('-->', openAt + 4);
            if (close < 0) return null;
            cursor = close + 3;
            continue;
        }
        if (text.startsWith('<![CDATA[', openAt)) {
            const close = text.indexOf(']]>', openAt + 9);
            if (close < 0) return null;
            cursor = close + 3;
            continue;
        }
        if (text.startsWith('<?', openAt)) {
            const close = text.indexOf('?>', openAt + 2);
            if (close < 0) return null;
            cursor = close + 2;
            continue;
        }
        const end = tagEnd(text, openAt);
        if (end < 0) return null;
        const tag = text.slice(openAt, end + 1);
        const match = /^<\s*(\/?)\s*([a-zA-Z][\w:-]*)/.exec(tag);
        if (match && match[2].toLowerCase() === name.toLowerCase()) {
            if (match[1] === '/') {
                depth -= 1;
                if (depth === 0) {
                    return { name, start, end: end + 1, open, markup: text.slice(start, end + 1) };
                }
            } else if (!/\/\s*>$/.test(tag)) {
                depth += 1;
            }
        }
        cursor = end + 1;
    }
    return null;
}

/**
 * Split a multi-layer SVG document into layer documents.
 *
 * Every top-level `<g>` (or direct drawing element) becomes a layer in document order; the
 * shared definitions are repeated in every layer document. A document without top-level
 * layers returns an empty list: the whole SVG is still the layered document itself.
 * @param {string|Buffer} input
 * @returns {{ rootOpen: string|null, shared: string, layers: Array<{ index: number, id: string,
 *   name: string, markup: string, svg: string }> }}
 * @exports
 * @ai.hint pure
 */
export function splitSvgLayers(input) {
    const text = Buffer.isBuffer(input) ? input.toString('utf8') : String(input ?? '');
    const rootMatch = /<svg\b/i.exec(text);
    if (!rootMatch) return { rootOpen: null, shared: '', layers: [] };
    const rootStart = rootMatch.index;
    const rootEnd = tagEnd(text, rootStart);
    if (rootEnd < 0) return { rootOpen: null, shared: '', layers: [] };
    const prolog = text.slice(0, rootStart).trim();
    const rootOpen = text.slice(rootStart, rootEnd + 1);
    if (/\/\s*>$/.test(rootOpen)) return { rootOpen, shared: '', layers: [] };
    const lower = text.toLowerCase();
    const closeStart = lower.lastIndexOf('</svg');
    if (closeStart < rootEnd) return { rootOpen, shared: '', layers: [] };
    const closeEnd = text.indexOf('>', closeStart);
    const closing = closeEnd < 0 ? '</svg>' : text.slice(closeStart, closeEnd + 1);

    const shared = [];
    const layers = [];
    let cursor = rootEnd + 1;
    while (cursor < closeStart) {
        const char = text[cursor];
        if (/\s/.test(char)) { cursor += 1; continue; }
        if (text.startsWith('<!--', cursor)) {
            const close = text.indexOf('-->', cursor + 4);
            cursor = close < 0 ? closeStart : close + 3;
            continue;
        }
        if (text.startsWith('<![CDATA[', cursor)) {
            const close = text.indexOf(']]>', cursor + 9);
            cursor = close < 0 ? closeStart : close + 3;
            continue;
        }
        if (text.startsWith('<?', cursor)) {
            const close = text.indexOf('?>', cursor + 2);
            cursor = close < 0 ? closeStart : close + 2;
            continue;
        }
        if (char !== '<') { cursor += 1; continue; }
        const element = elementAt(text, cursor);
        if (!element || element.end > closeStart) break;
        cursor = element.end;
        const name = element.name.toLowerCase();
        if (SHARED_TAGS.has(name)) {
            shared.push(element.markup);
            continue;
        }
        const attributes = attributesOf(element.open);
        const label = attributes['inkscape:label'] ?? attributes['data-name']
            ?? attributes['data-layer-name'] ?? attributes['aria-label'] ?? attributes.id ?? '';
        const index = layers.length;
        layers.push({
            index,
            id: String(attributes.id ?? '').trim() || `layer-${index + 1}`,
            name: String(label).trim() || (name === 'g' ? `layer-${index + 1}` : name),
            markup: element.markup,
        });
    }

    const sharedMarkup = shared.join('\n');
    const out = layers.map((layer) => ({
        ...layer,
        svg: `${prolog ? `${prolog}\n` : ''}${rootOpen}${sharedMarkup ? `\n${sharedMarkup}` : ''}\n${layer.markup}\n${closing}`,
    }));
    return { rootOpen, shared: sharedMarkup, layers: out };
}
