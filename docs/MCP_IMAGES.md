# MCP raster images in the web chat

This is on by default when the loaded model can read pictures, and off when it cannot. To turn it off, add `"mcp": {"image_results": false}` to the run configuration (beside the other MCP settings); `true` turns it on. The value must be a JSON boolean (`true` or `false`); strings and numbers are rejected. When it is off, the model gets the tool's text only, and the stream events are the same as before.

MCP image results are cached by SHA-256 next to the run configuration, in `<config-stem>.tool-media/`. The web chat receives small same-origin references instead of embedding base64 in chat history. PNG, JPEG and WebP are supported; SVG and arbitrary file/resource URIs are not rendered. Each call displays at most four images, each with at most 24 million base64 characters (about 18 MB decoded). If the cache cannot be written, the chat retains the text result and logs the cache error.

`GET /tool-media/<sha256>.<extension>` uses the existing server API authentication, validates the basename, and serves only cached raster files. The web client fetches images with its existing authorization headers, displays them outside collapsed tool details, and provides a blob download link. The cache persists across server restarts; if its files are removed, older image references are replaced with an image-omitted text note when preparing later turns. Disabling the feature or removing MCP configuration does the same, while preserving the tool text and allowing the conversation to continue. Malformed references are still rejected. A global disk-retention policy is not implemented yet.

When the server has a vision encoder, tool images enter its existing image preparation path. Subsequent browser turns send `strata-tool-media:<basename>` references; the authenticated server resolves these only inside its cache. With no vision encoder, images remain visible to the user and the model receives the existing text-only fallback. This adds image transport, not a vision model.

Search and image generation are supplied by configured MCP servers. Strata does not bundle a paid search provider or a ComfyUI installation. Machine-specific adapters and lifecycle hooks are not included in this change.

## A picture a tool left as base64 in its text

A client that runs the MCP server itself (Chatbox, and the other clients built on the AI SDK) does not send the picture as an image part: for a chat-completions upstream the SDK JSON-stringifies a `content` tool output, so the base64 lands inside the tool message. Strata's tokenizer is byte-level, so a 2.2 MB photo is 3,117,060 characters and the same number of prompt tokens, re-paid on every turn because clients resend the whole history - one live conversation carrying one resized picture's base64 measured 144,795 prompt tokens - and a request that size fails before it reaches the model. `Service._lift_pictures_from_tool_text` takes such a picture out of the tool's text and hands it to the picture encoder, leaving the line `[image (image/png, 1,508 bytes)]` where the base64 was so the model still knows what it is looking at. Only a tool's own text is read this way (a user who writes base64 into a message means the characters, and a client that can send an image part already does), a run of base64 is recognised by the picture's magic number rather than by any label a client sends, and the caps are the two numbers above: `MAX_RESULT_IMAGES` pictures per result and `MAX_IMAGE_CHARS` base64 characters each - the same constants the caching path reads, so the two paths cannot drift apart. A run past the size cap is named in the text without ever being decoded, and a picture that is accepted is decoded once per request and reused by both picture passes. `"image_results": false` above keeps the picture from the model and leaves the naming line: it never puts the base64 back into the context. The check runs on every request, because clients resend the whole history every turn.

## Validation without a GPU
## Validation without a GPU

```powershell
python -m unittest serve.test_mcp serve.test_mcp_media serve.test_tool_text_images
node --check terminal/serve/web/app.js
git diff --check
```

The transport tests use an existing mock engine and scripted tool response. They verify authenticated binary delivery, invalid media rejection, path traversal refusal, streaming metadata, forwarding to vision preparation and subsequent-turn cache resolution. They do not establish visual understanding or generation quality.

## Browser layout checks

Use a configured image MCP fixture and the mock engine; no GPU is needed for the transport or layout check. Include a long tool name and long text result, and check a running call while Stop is visible. At viewport widths 320, 390, 640, 768 and 1280 pixels, the document must not be wider than the viewport and the preview must fit its chat bubble. Also expand tool details, reload the page, and check that the preview and download link return. A missing cache may remove the picture but must not prevent the next text turn.
