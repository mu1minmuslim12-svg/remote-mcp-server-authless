import { McpServer } from "@modelcontextprotocol/server";
import { createMcpHandler } from "agents/mcp/server";
import { z } from "zod";

let GEMINI_API_KEY = "";

function createServer() {
	const server = new McpServer({ name: "Gemini", version: "1.0.0" });

	server.registerTool(
		"ask_gemini",
		{
			description: "Stellt Google Gemini eine Frage und gibt die Antwort zurück.",
			inputSchema: z.object({
				prompt: z.string().describe("Frage oder Aufgabe für Gemini"),
				model: z.string().optional().describe("Modellname, Standard: gemini-flash-latest"),
			}),
		},
		async ({ prompt, model }) => {
			const m = model || "gemini-flash-latest";
			const res = await fetch(
				`https://generativelanguage.googleapis.com/v1beta/models/${m}:generateContent`,
				{
					method: "POST",
					headers: { "Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY },
					body: JSON.stringify({ contents: [{ role: "user", parts: [{ text: prompt }] }] }),
				},
			);
			const data: any = await res.json();
			if (!res.ok) {
				return { content: [{ type: "text", text: `Fehler ${res.status}: ${JSON.stringify(data)}` }], isError: true };
			}
			const text =
				data.candidates?.[0]?.content?.parts?.map((p: any) => p.text ?? "").join("") || "(keine Antwort)";
			return { content: [{ type: "text", text }] };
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
