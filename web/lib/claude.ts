import "server-only";
import Anthropic from "@anthropic-ai/sdk";
import { zodOutputFormat } from "@anthropic-ai/sdk/helpers/zod";
import fs from "node:fs";
import path from "node:path";
import { z } from "zod";
import { config } from "./env";

export class ClaudeUnavailableError extends Error {
  constructor(message = "Claude API key is missing. Set EXPLODINATOR_PROVIDER_ANTHROPIC_API_KEY in the repo-root .env and restart the dev server.") {
    super(message);
  }
}

let client: Anthropic | null = null;
let clientKey: string | undefined;

export function claudeConfigured() {
  return !!config.anthropicApiKey;
}

function getClient(): Anthropic {
  const key = config.anthropicApiKey;
  if (!key) throw new ClaudeUnavailableError();
  if (!client || clientKey !== key) {
    client = new Anthropic({ apiKey: key });
    clientKey = key;
  }
  return client;
}

type ImageMedia = "image/png" | "image/jpeg" | "image/webp" | "image/gif";

function imageBlockFromFile(file: string): Anthropic.ImageBlockParam {
  const ext = path.extname(file).toLowerCase();
  const media: ImageMedia =
    ext === ".jpg" || ext === ".jpeg" ? "image/jpeg" : ext === ".webp" ? "image/webp" : "image/png";
  return {
    type: "image",
    source: { type: "base64", media_type: media, data: fs.readFileSync(file).toString("base64") },
  };
}

export function imageBlockFromDataUrl(dataUrl: string): Anthropic.ImageBlockParam {
  const m = /^data:(image\/(?:png|jpeg|webp|gif));base64,(.+)$/.exec(dataUrl);
  if (!m) throw new Error("image must be a base64 data URL (png/jpeg/webp)");
  return { type: "image", source: { type: "base64", media_type: m[1] as ImageMedia, data: m[2] } };
}

/** Wrap Anthropic SDK errors in something readable. */
function wrap(err: unknown): never {
  if (err instanceof Anthropic.AuthenticationError) {
    throw new ClaudeUnavailableError("Claude rejected the API key (401). Check EXPLODINATOR_PROVIDER_ANTHROPIC_API_KEY in the repo-root .env.");
  }
  if (err instanceof Anthropic.APIError) {
    throw new Error(`Claude API error ${err.status ?? ""}: ${err.message}`);
  }
  throw err;
}

// ---------------- identify ----------------

export const IdentifySchema = z.object({
  subject: z.enum(["object", "person", "animal"]),
  candidates: z.array(z.string()).describe("Up to 5 short candidate names, most likely first"),
});
export type IdentifyResult = z.infer<typeof IdentifySchema>;

export async function identifyObject(imagePath: string): Promise<IdentifyResult> {
  const anthropic = getClient();
  try {
    const msg = await anthropic.messages.parse({
      model: config.claudeModel,
      max_tokens: 4000,
      output_config: { effort: "low", format: zodOutputFormat(IdentifySchema) },
      messages: [
        {
          role: "user",
          content: [
            imageBlockFromFile(imagePath),
            {
              type: "text",
              text:
                "This is a cut-out of the main subject of a user's photo. " +
                "Set `subject` to \"person\" if it shows a human (or human body part), \"animal\" if it shows a living animal or pet, otherwise \"object\". " +
                "Give up to 5 short, everyday candidate names for what the object is (e.g. \"reading glasses\", \"Rubik's cube\"), most likely first, 1–4 words each, lowercase except proper nouns. " +
                "If it is a person or animal, candidates may be empty.",
            },
          ],
        },
      ],
    });
    const out = msg.parsed_output;
    if (!out) throw new Error(`Claude returned no structured output (stop_reason=${msg.stop_reason})`);
    return { subject: out.subject, candidates: out.candidates.slice(0, 5) };
  } catch (err) {
    wrap(err);
  }
}

// ---------------- part naming ----------------

export const PartNamesSchema = z.object({
  parts: z.array(z.object({ id: z.string(), name: z.string() })),
});
export type PartNames = z.infer<typeof PartNamesSchema>;

export async function nameParts(
  objectName: string,
  parts: { id: string; image: string }[],
): Promise<PartNames> {
  const anthropic = getClient();
  const content: Anthropic.ContentBlockParam[] = [
    {
      type: "text",
      text:
        `These are renders of the parts of a 3D model of a "${objectName || "object"}" that was split automatically into ${parts.length} parts. ` +
        "Each image shows one part: on the left the whole object with that part highlighted in orange, on the right the part on its own. " +
        "The split is automatic, so a part may be a fragment or a combination of real components. " +
        "The model was reconstructed from a single photo, so transparent or see-through components (lenses, glass, clear plastic, windows) " +
        "are solid surfaces painted with whatever was behind them in the photo (e.g. a wooden desk texture). " +
        "Name such a part by the component it fills (e.g. \"left lens\"), not by its texture (not \"backdrop patch\" or \"shadow\"). " +
        "Give each part a short name (1–3 words, e.g. \"left lens\", \"right temple arm\", \"bridge\"). " +
        "Use distinct names; if two parts are the same kind, distinguish them (left/right, upper/lower, 1/2). " +
        "Return one entry per part id, using the exact ids given.",
    },
  ];
  for (const p of parts) {
    content.push({ type: "text", text: `Part id: ${p.id}` });
    content.push(imageBlockFromDataUrl(p.image));
  }
  try {
    const msg = await anthropic.messages.parse({
      model: config.claudeModel,
      max_tokens: 8000,
      output_config: { effort: "low", format: zodOutputFormat(PartNamesSchema) },
      messages: [{ role: "user", content }],
    });
    const out = msg.parsed_output;
    if (!out) throw new Error(`Claude returned no structured output (stop_reason=${msg.stop_reason})`);
    return out;
  } catch (err) {
    wrap(err);
  }
}
