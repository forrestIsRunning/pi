import { existsSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	type CredentialStore,
	InMemoryCredentialStore,
	InMemoryModelsStore,
	type Provider,
} from "@earendil-works/pi-ai";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createAgentSessionServices } from "../src/core/agent-session-services.ts";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { ModelConfig } from "../src/core/model-config.ts";
import { ModelRuntime } from "../src/core/model-runtime.ts";
import { SettingsManager } from "../src/core/settings-manager.ts";

function testModel(id: string) {
	return {
		id,
		name: id,
		reasoning: false,
		input: ["text"] as ("text" | "image")[],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 8192,
		maxTokens: 4096,
	};
}

function nativeProvider(id: string): Provider {
	const model = {
		...testModel(`${id}-model`),
		api: "openai-completions" as const,
		provider: id,
		baseUrl: "https://native.example.test/v1",
	};
	return {
		id,
		name: id,
		auth: {
			apiKey: {
				name: "API key",
				resolve: async () => ({ auth: { apiKey: `${id}-key` }, source: "native" }),
			},
		},
		getModels: () => [model],
		stream: () => {
			throw new Error("unused");
		},
		streamSimple: () => {
			throw new Error("unused");
		},
	};
}

// Regression for #12807: burst provider and virtual-model registrations must coalesce full refreshes.
describe("ModelRuntime registration refresh coalescing", () => {
	const tempDirs: string[] = [];

	afterEach(() => {
		vi.restoreAllMocks();
		vi.useRealTimers();
		for (const dir of tempDirs.splice(0)) {
			if (existsSync(dir)) rmSync(dir, { recursive: true, force: true });
		}
	});

	it("coalesces a 30-provider burst and mixed mutations into one full refresh", async () => {
		let listCalls = 0;
		const base = new InMemoryCredentialStore();
		const credentials: CredentialStore = {
			read: (providerId, options) => base.read(providerId, options),
			list: async (options) => {
				listCalls++;
				return base.list(options);
			},
			modify: (providerId, fn, options) => base.modify(providerId, fn, options),
			delete: (providerId, options) => base.delete(providerId, options),
		};
		const runtime = await ModelRuntime.create({
			credentials,
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const refreshSpy = vi.spyOn(runtime, "refresh");
		listCalls = 0;

		for (let i = 0; i < 30; i++) {
			runtime.registerProvider(`repro-${i}`, {
				baseUrl: "http://127.0.0.1:9",
				apiKey: "repro",
				api: "openai-completions",
				models: [testModel(`repro-${i}`)],
			});
		}
		runtime.registerNativeProvider(nativeProvider("native-keep"));
		runtime.registerNativeProvider(nativeProvider("native-drop"));
		runtime.unregisterProvider("native-drop");
		runtime.unregisterProvider("repro-29");
		runtime.registerVirtualModel({
			provider: "virtual-suite",
			id: "v-keep",
			name: "v-keep",
			input: ["text"],
			route: async () => {
				throw new Error("unused");
			},
		});
		runtime.registerVirtualModel({
			provider: "virtual-suite",
			id: "v-drop",
			name: "v-drop",
			input: ["text"],
			route: async () => {
				throw new Error("unused");
			},
		});
		runtime.unregisterVirtualModel("virtual-suite", "v-drop");
		runtime.unregisterVirtualModel("virtual-suite", "missing");

		await vi.waitFor(() => expect(listCalls).toBe(1));

		expect(refreshSpy).toHaveBeenCalledTimes(1);
		expect(runtime.getModel("repro-0", "repro-0")).toBeDefined();
		expect(runtime.getModel("repro-28", "repro-28")).toBeDefined();
		expect(runtime.getModel("repro-29", "repro-29")).toBeUndefined();
		expect(runtime.getModel("native-keep", "native-keep-model")).toBeDefined();
		expect(runtime.getModel("native-drop", "native-drop-model")).toBeUndefined();
		expect(runtime.getModel("virtual-suite", "v-keep")).toBeDefined();
		expect(runtime.getModel("virtual-suite", "v-drop")).toBeUndefined();
		expect(runtime.hasConfiguredAuth("repro-0")).toBe(true);
		expect(runtime.hasConfiguredAuth("native-keep")).toBe(true);
		expect(runtime.hasConfiguredAuth("virtual-suite")).toBe(true);
	});

	it("runs only the explicit startup refresh when createAgentSessionServices flushes registrations", async () => {
		const tempDir = join(tmpdir(), `pi-reg-coalesce-${Date.now()}-${Math.random().toString(36).slice(2)}`);
		const agentDir = join(tempDir, "agent");
		mkdirSync(agentDir, { recursive: true });
		tempDirs.push(tempDir);

		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const refreshSpy = vi.spyOn(runtime, "refresh");

		await createAgentSessionServices({
			cwd: tempDir,
			agentDir,
			modelRuntime: runtime,
			settingsManager: SettingsManager.inMemory(),
			resourceLoaderOptions: {
				noExtensions: true,
				noSkills: true,
				noPromptTemplates: true,
				noThemes: true,
				extensionFactories: [
					(pi) => {
						for (let i = 0; i < 12; i++) {
							pi.registerProvider(`ext-prov-${i}`, {
								baseUrl: "http://127.0.0.1:9",
								apiKey: "repro",
								api: "openai-completions",
								models: [testModel(`ext-model-${i}`)],
							});
						}
						pi.registerProvider(nativeProvider("ext-native"));
						pi.registerVirtualModel({
							provider: "ext-virtual",
							id: "router",
							name: "router",
							input: ["text"],
							route: async () => {
								throw new Error("unused");
							},
						});
					},
				],
			},
		});

		expect(refreshSpy).toHaveBeenCalledTimes(1);
		expect(runtime.getModel("ext-prov-0", "ext-model-0")).toBeDefined();
		expect(runtime.getModel("ext-prov-11", "ext-model-11")).toBeDefined();
		expect(runtime.getModel("ext-native", "ext-native-model")).toBeDefined();
		expect(runtime.getModel("ext-virtual", "router")).toBeDefined();
	});

	it("coalesces registrations made while a refresh is in flight into one follow-up pass", async () => {
		let blockFirstPass = false;
		let markFirstPassStarted = () => {};
		let finishFirstPass = () => {};
		const firstPassStarted = new Promise<void>((resolve) => {
			markFirstPassStarted = resolve;
		});
		const firstPassGate = new Promise<void>((resolve) => {
			finishFirstPass = resolve;
		});

		const base = new InMemoryCredentialStore();
		const credentials: CredentialStore = {
			read: (providerId, options) => base.read(providerId, options),
			list: async (options) => {
				if (blockFirstPass) {
					blockFirstPass = false;
					markFirstPassStarted();
					await firstPassGate;
				}
				return base.list(options);
			},
			modify: (providerId, fn, options) => base.modify(providerId, fn, options),
			delete: (providerId, options) => base.delete(providerId, options),
		};
		const runtime = await ModelRuntime.create({
			credentials,
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const refreshSpy = vi.spyOn(runtime, "refresh");
		blockFirstPass = true;

		runtime.registerNativeProvider(nativeProvider("first"));
		await firstPassStarted;
		expect(refreshSpy).toHaveBeenCalledTimes(1);

		for (let i = 0; i < 10; i++) {
			runtime.registerNativeProvider(nativeProvider(`queued-${i}`));
			await Promise.resolve();
		}
		expect(refreshSpy).toHaveBeenCalledTimes(1);

		finishFirstPass();
		await vi.waitFor(() => expect(runtime.hasConfiguredAuth("queued-9")).toBe(true));

		expect(refreshSpy).toHaveBeenCalledTimes(2);
		expect(runtime.getAvailableSnapshot().map((m) => m.id)).toContain("queued-9-model");
	});

	it("unblocks after a rejected or 10s-stalled pass without letting late ModelConfig.load clobber newer config", async () => {
		const tempDir = join(tmpdir(), `pi-reg-timeout-${Date.now()}-${Math.random().toString(36).slice(2)}`);
		mkdirSync(tempDir, { recursive: true });
		tempDirs.push(tempDir);
		const modelsPath = join(tempDir, "models.json");
		writeFileSync(modelsPath, JSON.stringify({ providers: {} }));

		let markStarted = () => {};
		let mode: "normal" | "reject" | "hang" = "normal";
		const base = new InMemoryCredentialStore();
		const credentials: CredentialStore = {
			read: (providerId, options) => base.read(providerId, options),
			list: async (options) => {
				if (mode === "reject") {
					mode = "normal";
					markStarted();
					throw new Error("transient list failure");
				}
				if (mode === "hang") {
					mode = "normal";
					markStarted();
					return new Promise<never>(() => {});
				}
				return base.list(options);
			},
			modify: (providerId, fn, options) => base.modify(providerId, fn, options),
			delete: (providerId, options) => base.delete(providerId, options),
		};
		const runtime = await ModelRuntime.create({
			credentials,
			modelsStore: new InMemoryModelsStore(),
			modelsPath,
			allowModelNetwork: false,
		});
		const refreshSpy = vi.spyOn(runtime, "refresh");

		// 1. Rejection on pass 1 still runs queued follow-up pass.
		const rejectStarted = new Promise<void>((resolve) => {
			markStarted = resolve;
		});
		mode = "reject";
		runtime.registerNativeProvider(nativeProvider("after-reject-1"));
		await rejectStarted;
		runtime.registerNativeProvider(nativeProvider("after-reject-2"));
		await vi.waitFor(() => expect(runtime.hasConfiguredAuth("after-reject-2")).toBe(true));
		expect(refreshSpy).toHaveBeenCalledTimes(2);
		expect(runtime.getError()).toBeUndefined();

		// 2. Single-provider hang (#7301) times out at 10 s even before any newer registration arrives,
		// and a stalled ModelConfig.load resolving late never overwrites newer models.json config.
		vi.useFakeTimers();
		const realLoad = ModelConfig.load.bind(ModelConfig);
		let stallNextLoad = true;
		let markStalledLoad = () => {};
		let releaseStalledLoad: ((config: ModelConfig) => void) | undefined;
		const stalledLoadStarted = new Promise<void>((resolve) => {
			markStalledLoad = resolve;
		});
		const staleSnapshot = await realLoad(modelsPath);
		vi.spyOn(ModelConfig, "load").mockImplementation(async (path) => {
			if (stallNextLoad) {
				stallNextLoad = false;
				markStalledLoad();
				return new Promise<ModelConfig>((resolve) => {
					releaseStalledLoad = resolve;
				});
			}
			return realLoad(path);
		});

		runtime.registerProvider("config-target", {
			baseUrl: "https://target.example.test/v1",
			apiKey: "key",
			api: "openai-completions",
			models: [testModel("m1")],
		});
		await stalledLoadStarted;

		// Single registration times out after 10 s without needing a second registration to arm it.
		await vi.advanceTimersByTimeAsync(10_000);
		vi.useRealTimers();

		writeFileSync(
			modelsPath,
			JSON.stringify({
				providers: {
					"config-target": {
						modelOverrides: { m1: { contextWindow: 2222 } },
					},
				},
			}),
		);
		runtime.registerNativeProvider(nativeProvider("after-timeout"));
		await vi.waitFor(() => expect(runtime.hasConfiguredAuth("after-timeout")).toBe(true));
		expect(runtime.getModel("config-target", "m1")?.contextWindow).toBe(2222);

		releaseStalledLoad?.(staleSnapshot);
		await Promise.resolve();
		expect(runtime.getModel("config-target", "m1")?.contextWindow).toBe(2222);
	});

	it("disarms redundant background refresh for immediate scoped network refresh and re-arms on abort", async () => {
		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});
		const refreshSpy = vi.spyOn(runtime, "refresh");

		// 1. Immediate provider-scoped network refresh disarms the pending registration pass for "scoped-live".
		runtime.registerProvider("scoped-live", {
			baseUrl: "https://scoped-live.example.test/v1",
			apiKey: "live-key",
			api: "openai-completions",
			refreshModels: async (ctx) => (ctx.allowNetwork ? [testModel("live-model")] : []),
		});
		await runtime.refresh({ providers: ["scoped-live"], allowNetwork: true });
		await Promise.resolve();
		expect(refreshSpy).toHaveBeenCalledTimes(1);
		expect(runtime.getModel("scoped-live", "live-model")).toBeDefined();

		// 2. Aborted explicit scoped or full refreshes re-arm the background refresh.
		runtime.registerNativeProvider(nativeProvider("aborted-scoped"));
		const scopedAbort = new AbortController();
		const scopedPromise = runtime.refresh({ providers: ["aborted-scoped"], signal: scopedAbort.signal });
		scopedAbort.abort();
		await expect(scopedPromise).resolves.toMatchObject({ aborted: true });
		await vi.waitFor(() => expect(runtime.hasConfiguredAuth("aborted-scoped")).toBe(true));

		runtime.registerNativeProvider(nativeProvider("aborted-full"));
		const fullAbort1 = new AbortController();
		const fullAbort2 = new AbortController();
		const f1 = runtime.refresh({ allowNetwork: false, signal: fullAbort1.signal });
		const f2 = runtime.refresh({ allowNetwork: false, signal: fullAbort2.signal });
		fullAbort1.abort();
		fullAbort2.abort();
		await expect(f1).resolves.toMatchObject({ aborted: true });
		await expect(f2).resolves.toMatchObject({ aborted: true });
		await vi.waitFor(() => expect(runtime.hasConfiguredAuth("aborted-full")).toBe(true));
	});

	it("preserves credential-restricted filterModels exclusions across synchronous updates and timed-out rebuilds", async () => {
		const runtime = await ModelRuntime.create({
			credentials: AuthStorage.inMemory(),
			modelsStore: new InMemoryModelsStore(),
			modelsPath: null,
			allowModelNetwork: false,
		});

		let slowChecks = false;
		const allowed = {
			...testModel("allowed-model"),
			api: "openai-completions" as const,
			provider: "restricted",
			baseUrl: "https://restricted.example.test/v1",
		};
		const excluded = {
			...testModel("excluded-model"),
			api: "openai-completions" as const,
			provider: "restricted",
			baseUrl: "https://restricted.example.test/v1",
		};
		runtime.registerNativeProvider({
			id: "restricted",
			name: "Restricted",
			auth: {
				apiKey: {
					name: "Restricted key",
					resolve: async () => {
						if (slowChecks) await new Promise<void>((resolve) => setTimeout(resolve, 11_000));
						return { auth: { apiKey: "restricted-key" }, source: "restricted" };
					},
				},
			},
			getModels: () => [allowed, excluded],
			filterModels: (models) => models.filter((model) => model.id === "allowed-model"),
			stream: () => {
				throw new Error("unused");
			},
			streamSimple: () => {
				throw new Error("unused");
			},
		});
		await vi.waitFor(() => expect(runtime.getAvailableSnapshot().map((m) => m.id)).toContain("allowed-model"));
		expect(runtime.getAvailableSnapshot().map((m) => m.id)).not.toContain("excluded-model");

		vi.useFakeTimers();
		slowChecks = true;
		runtime.registerProvider("peer", {
			baseUrl: "https://peer.example.test/v1",
			apiKey: "peer-key",
			api: "openai-completions",
			models: [testModel("peer-model")],
		});
		expect(runtime.getAvailableSnapshot().map((m) => m.id)).toContain("peer-model");
		expect(runtime.getAvailableSnapshot().map((m) => m.id)).not.toContain("excluded-model");

		await vi.advanceTimersByTimeAsync(10_000);
		vi.useRealTimers();
		expect(runtime.getAvailableSnapshot().map((m) => m.id)).toContain("allowed-model");
		expect(runtime.getAvailableSnapshot().map((m) => m.id)).not.toContain("excluded-model");
	});
});
