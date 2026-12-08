import { McpServer } from "@modelcontextprotocol/server";
import { createMcpHandler } from "agents/mcp/server";
import { z } from "zod";

// ===== Einstellungen =====
const GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models";
const DEFAULT_MODEL = "gemini-4-hydrogen";
// Wenn Hydrogen überlastet ist oder das Limit erreicht ist, werden diese Modelle probiert:
const FALLBACK_MODELS = ["gemini-flash-latest", "gemini-flash-lite-latest"];

type Level = "low" | "medium" | "high" | "xhigh";
const LEVEL_NAMES: Record<Level, string> = {
	low: "niedrig",
	medium: "mittel",
	high: "hoch",
	xhigh: "sehr hoch",
};

let GEMINI_API_KEY = "";

const thinkingSchema = z
	.enum(["low", "medium", "high", "xhigh"])
	.optional()
	.describe(
		"Denkstufe: low = niedrig (schnell), medium = mittel (Standard), high = hoch, xhigh = sehr hoch (nur Hydrogen, kann lange dauern)",
	);
const modelSchema = z
	.string()
	.optional()
	.describe(
		"Nur angeben, wenn ausdrücklich ein anderes Modell gewünscht ist (z. B. gemini-flash-latest). Standard: gemini-4-hydrogen, bei Überlastung automatisch Ausweichmodell",
	);

// xhigh gibt es nur bei Hydrogen/Neon, andere Modelle bekommen dann "high"
function levelFor(model: string, level: Level): Level {
	if (level === "xhigh" && !/hydrogen|neon/.test(model)) return "high";
	return level;
}

function formatAnswer(model: string, level: Level, data: any, withSources: boolean): string {
	const cand = data?.candidates?.[0];
	const parts: any[] = cand?.content?.parts ?? [];
	let text = parts
		.filter((p) => !p.thought)
		.map((p) => p.text ?? "")
		.join("")
		.trim();
	if (!text) {
		const reason = cand?.finishReason ?? data?.promptFeedback?.blockReason ?? "unbekannt";
		text = `(Keine Antwort erhalten. Grund: ${reason})`;
	}
	let out = `[${model} · Denkstufe ${LEVEL_NAMES[level]}]\n\n${text}`;
	if (withSources) {
		const chunks: any[] = cand?.groundingMetadata?.groundingChunks ?? [];
		const sources = chunks
			.filter((c) => c?.web?.uri)
			.map((c, i) => `${i + 1}. ${c.web.title ?? "Quelle"}: ${c.web.uri}`);
		out += sources.length
			? `\n\nQuellen:\n${sources.join("\n")}`
			: "\n\n(Google hat keine Quellen zurückgegeben.)";
	}
	return out;
}

async function callGemini(opts: {
	parts: any[];
	level?: Level;
	model?: string;
	search?: boolean;
}): Promise<{ text: string; isError: boolean }> {
	const level = opts.level ?? "medium";
	const models = opts.model ? [opts.model] : [DEFAULT_MODEL, ...FALLBACK_MODELS];
	let lastError = "";
	for (const m of models) {
		const lv = levelFor(m, level);
		const body: any = {
			contents: [{ role: "user", parts: opts.parts }],
			generationConfig: { thinkingConfig: { thinkingLevel: lv } },
		};
		if (opts.search) body.tools = [{ google_search: {} }];
		let res: Response;
		try {
			res = await fetch(`${GEMINI_BASE}/${m}:generateContent`, {
				method: "POST",
				headers: { "Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY },
				body: JSON.stringify(body),
			});
		} catch (e: any) {
			lastError = `Netzwerkfehler bei ${m}: ${e?.message ?? e}`;
			continue;
		}
		let data: any = null;
		try {
			data = await res.json();
		} catch {
			data = null;
		}
		if (res.ok) return { text: formatAnswer(m, lv, data, !!opts.search), isError: false };
		lastError = `Fehler ${res.status} bei ${m}: ${data?.error?.message ?? JSON.stringify(data)}`;
		// Nur bei Überlastung, Limit, Serverfehler oder unbekanntem Modell das nächste Modell probieren
		if (![404, 429, 500, 503].includes(res.status)) break;
	}
	return { text: lastError, isError: true };
}

// ===== Hilfsfunktionen für Medien-Links =====
function normalizeYouTube(url: string): string | null {
	const u = url.trim();
	let m = u.match(/youtu\.be\/([\w-]{6,})/i);
	if (m) return `https://www.youtube.com/watch?v=${m[1]}`;
	m = u.match(/youtube\.com\/(?:shorts|live|embed)\/([\w-]{6,})/i);
	if (m) return `https://www.youtube.com/watch?v=${m[1]}`;
	m = u.match(/youtube\.com\/watch\?(?:.*&)?v=([\w-]{6,})/i);
	if (m) return `https://www.youtube.com/watch?v=${m[1]}`;
	return null;
}

const EXT_MIME: Record<string, string> = {
	".jpg": "image/jpeg",
	".jpeg": "image/jpeg",
	".png": "image/png",
	".webp": "image/webp",
	".gif": "image/gif",
	".heic": "image/heic",
	".pdf": "application/pdf",
	".mp4": "video/mp4",
	".mov": "video/quicktime",
	".webm": "video/webm",
	".mp3": "audio/mpeg",
	".wav": "audio/wav",
	".m4a": "audio/mp4",
};

function mimeFromExtension(url: string): string | undefined {
	const path = url.toLowerCase().split(/[?#]/)[0];
	for (const [ext, mime] of Object.entries(EXT_MIME)) if (path.endsWith(ext)) return mime;
	return undefined;
}

async function mimeFromServer(url: string): Promise<string | undefined> {
	const read = (r: Response) => r.headers.get("content-type")?.split(";")[0].trim() || undefined;
	try {
		const r = await fetch(url, { method: "HEAD", redirect: "follow" });
		const ct = read(r);
		if (r.ok && ct) return ct;
	} catch {}
	try {
		const r = await fetch(url, { headers: { Range: "bytes=0-0" }, redirect: "follow" });
		const ct = read(r);
		await r.body?.cancel();
		return ct;
	} catch {
		return undefined;
	}
}

function result(r: { text: string; isError: boolean }) {
	return { content: [{ type: "text" as const, text: r.text }], isError: r.isError };
}

// ===== MCP-Server mit drei Werkzeugen =====
function createServer() {
	const server = new McpServer({ name: "Gemini", version: "2.0.0" });

	server.registerTool(
		"ask_gemini",
		{
			title: "Gemini fragen",
			description:
				"Stellt Google Gemini (Standard: Gemini 4 Hydrogen) eine Frage oder Aufgabe und gibt die Antwort zurück. Mit 'thinking' die Denkstufe wählen.",
			inputSchema: z.object({
				prompt: z.string().describe("Frage oder Aufgabe für Gemini"),
				thinking: thinkingSchema,
				model: modelSchema,
			}),
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async ({ prompt, thinking, model }) =>
			result(await callGemini({ parts: [{ text: prompt }], level: thinking, model })),
	);

	server.registerTool(
		"gemini_search",
		{
			title: "Gemini mit Google-Suche",
			description:
				"Lässt Gemini mit Google-Suche antworten (aktuelle Infos aus dem Web) und gibt die Quellen mit zurück.",
			inputSchema: z.object({
				prompt: z.string().describe("Frage, die mit aktueller Google-Suche beantwortet werden soll"),
				thinking: thinkingSchema,
				model: modelSchema,
			}),
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async ({ prompt, thinking, model }) =>
			result(await callGemini({ parts: [{ text: prompt }], level: thinking, model, search: true })),
	);

	server.registerTool(
		"gemini_analyze_media",
		{
			title: "Gemini: Video, Bild oder PDF analysieren",
			description:
				"Lässt Gemini ein YouTube-Video (inkl. Ton), ein Bild, ein PDF, ein Video oder eine Audiodatei per öffentlichem Link analysieren. YouTube: normaler Video-Link. Andere Dateien: direkter https-Link auf die Datei, max. 15 MB.",
			inputSchema: z.object({
				url: z.string().describe("Öffentlicher Link: YouTube-Video oder direkter https-Link auf Bild/PDF/Video/Audio"),
				prompt: z
					.string()
					.optional()
					.describe("Was Gemini mit der Datei machen soll, z. B. 'Fasse das Video zusammen'"),
				mime_type: z
					.string()
					.optional()
					.describe("Nur nötig, wenn der Dateityp nicht erkannt wird, z. B. image/png"),
				thinking: thinkingSchema,
				model: modelSchema,
			}),
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async ({ url, prompt, mime_type, thinking, model }) => {
			const task = prompt?.trim() || "Beschreibe und fasse den Inhalt ausführlich auf Deutsch zusammen.";
			const yt = normalizeYouTube(url);
			let filePart: any;
			if (yt) {
				filePart = { file_data: { file_uri: yt } };
			} else {
				if (!/^https:\/\//i.test(url.trim())) {
					return result({ text: "Der Link muss mit https:// beginnen.", isError: true });
				}
				const mime = mime_type || mimeFromExtension(url) || (await mimeFromServer(url));
				if (!mime) {
					return result({
						text: "Dateityp nicht erkennbar. Bitte einen direkten Link auf die Datei verwenden oder mime_type angeben (z. B. image/jpeg).",
						isError: true,
					});
				}
				if (mime.startsWith("text/html")) {
					return result({
						text: "Der Link führt zu einer Webseite, nicht direkt zu einer Datei. Bitte einen direkten Bild-/PDF-/Video-Link oder einen YouTube-Link verwenden.",
						isError: true,
					});
				}
				filePart = { file_data: { file_uri: url.trim(), mime_type: mime } };
			}
			return result(await callGemini({ parts: [filePart, { text: task }], level: thinking, model }));
		},
	);

	return server;
}

const handler = createMcpHandler(createServer);

export default {
	fetch(request: Request, env: any, ctx: ExecutionContext) {
		const url = new URL(request.url);
		if (url.searchParams.get("token") !== env.ACCESS_TOKEN) {
			return new Response("Not found", { status: 404 });
		}
		GEMINI_API_KEY = env.GEMINI_API_KEY;
		return handler(request, env, ctx);
	},
} satisfies ExportedHandler<any>;
