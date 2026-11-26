import "server-only";
import { NextResponse } from "next/server";
import { MlRequestError, MlUnavailableError } from "./ml";
import { ClaudeUnavailableError } from "./claude";

export class HttpError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export function jsonError(status: number, error: string, extra?: Record<string, unknown>) {
  return NextResponse.json({ error, ...extra }, { status });
}

/** Map known errors to clear JSON responses. */
export function errorResponse(err: unknown) {
  if (err instanceof HttpError) return jsonError(err.status, err.message);
  if (err instanceof MlUnavailableError) return jsonError(503, err.message, { service: err.service });
  if (err instanceof ClaudeUnavailableError) return jsonError(503, err.message, { service: "claude" });
  if (err instanceof MlRequestError) return jsonError(502, err.message, { service: err.service });
  console.error("[api]", err);
  return jsonError(500, err instanceof Error ? err.message : String(err));
}

export async function readJson<T>(req: Request): Promise<T> {
  try {
    return (await req.json()) as T;
  } catch {
    throw new HttpError(400, "Request body must be JSON");
  }
}
