import { useState } from 'react';
import { createOpenAI } from '@ai-sdk/openai';
import { streamText } from 'ai';
import type { LanguageModelUsage } from 'ai';
import { useAiConnect } from '@tensorpass/aiconnect-react';

type BenchmarkMode = 'text' | 'tool';

interface ToolMeasurement {
  name: string;
  durationMs: number;
}

interface BenchmarkRun {
  id: number;
  mode: BenchmarkMode;
  ttftMs: number | null;
  totalMs: number;
  inputTokens: number | null;
  outputTokens: number | null;
  totalTokens: number | null;
  endToEndOutputRate: number | null;
  toolMeasurements: ToolMeasurement[];
}

export function PerformanceMonitor({ system }: { system: string }) {
  const { client, state } = useAiConnect();

  const [mode, setMode] = useState<BenchmarkMode>('text');
  const [prompt, setPrompt] = useState('Explain how a transformer model works.');
  const [response, setResponse] = useState('');
  const [runs, setRuns] = useState<BenchmarkRun[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function benchmark(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();

    if (!prompt.trim() || busy) return;

    setBusy(true);
    setError(null);
    setResponse('');

    const startedAt = performance.now();
    let firstTextAt: number | null = null;
    let output = '';
    let tokenUsage: LanguageModelUsage | null = null;

    const toolStartedAt = new Map<string, number>();
    const toolMeasurements: ToolMeasurement[] = [];

    try {
      if (mode === 'text') {
        const openai = createOpenAI({
          apiKey: client.sdkOptions.apiKey,
          fetch: client.fetch,
        });

        const result = streamText({
          model: openai('gpt-6-luna'),
          prompt: prompt.trim(),
        });

        for await (const part of result.fullStream) {
          if (part.type === 'text-delta') {
            if (firstTextAt === null && part.text.length > 0) {
              firstTextAt = performance.now();
            }

            output += part.text;
            setResponse(output);
          } else if (part.type === 'error') {
            throw part.error;
          }
        }

        tokenUsage = await result.usage;
      } else {
        const { runVercelAi } = await import('./sdkMode/vercelAiRun.ts');

        const controller = new AbortController();

        await runVercelAi({
          aiconnect: client,
          system,
          question: prompt.trim(),
          signal: controller.signal,

          onText: (delta) => {
            if (firstTextAt === null && delta.length > 0) {
              firstTextAt = performance.now();
            }

            output += delta;
            setResponse(output);
          },

          onToolCall: (call) => {
            toolStartedAt.set(call.id, performance.now());
          },

          onToolResult: (call) => {
            const toolStarted = toolStartedAt.get(call.id);

            if (toolStarted !== undefined) {
              toolMeasurements.push({
                name: call.name,
                durationMs: performance.now() - toolStarted,
              });

              toolStartedAt.delete(call.id);
            }
          },

          onUsage: (usage) => {
            tokenUsage = usage;
          },
        });
      }

      const finishedAt = performance.now();
      const totalMs = finishedAt - startedAt;

      const inputTokens = tokenUsage?.inputTokens ?? null;
      const outputTokens = tokenUsage?.outputTokens ?? null;

      const totalTokens =
        tokenUsage?.totalTokens ??
        (inputTokens !== null && outputTokens !== null
          ? inputTokens + outputTokens
          : null);

      const endToEndOutputRate =
        outputTokens !== null && totalMs > 0
          ? outputTokens / (totalMs / 1000)
          : null;

      setRuns((previous) => [
        {
          id: previous.length + 1,
          mode,
          ttftMs: firstTextAt === null ? null : firstTextAt - startedAt,
          totalMs,
          inputTokens,
          outputTokens,
          totalTokens,
          endToEndOutputRate,
          toolMeasurements: [...toolMeasurements],
        },
        ...previous,
      ]);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <h2>AI Performance Monitor</h2>
      <p>Measure end-to-end response performance through AI Connect.</p>

      <div>
        <button
          type="button"
          disabled={busy}
          onClick={() => {
            setMode('text');
            setPrompt('Explain how a transformer model works.');
            setResponse('');
          }}
        >
          Text Generation
        </button>

        <button
          type="button"
          disabled={busy}
          onClick={() => {
            setMode('tool');
            setPrompt('Recommend a calm book under 300 pages.');
            setResponse('');
          }}
        >
          Tool-assisted Generation
        </button>
      </div>

      <p>
        Current benchmark:{' '}
        {mode === 'text' ? 'Text Generation' : 'Tool-assisted Generation'}
      </p>

      <form onSubmit={benchmark}>
        <input
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          placeholder="Enter a benchmark prompt"
          disabled={busy}
        />

        <button
          type="submit"
          disabled={busy || state.status !== 'connected'}
        >
          {busy ? 'Running...' : 'Run benchmark'}
        </button>
      </form>

      {error && <p className="error">{error}</p>}

      {response && (
        <div className="turn">
          <h3>Response</h3>
          <p>{response}</p>
        </div>
      )}

      {runs.length > 0 && (
        <div>
          <h3>Benchmark history</h3>

          {runs.map((run) => (
            <div className="turn" key={run.id}>
              <strong>
                Run #{run.id} (
                {run.mode === 'text' ? 'Text' : 'Tool-assisted'})
              </strong>

              <p>
                TTFT:{' '}
                {run.ttftMs === null
                  ? 'N/A'
                  : `${run.ttftMs.toFixed(2)} ms`}
              </p>

              <p>Total latency: {run.totalMs.toFixed(2)} ms</p>

              <p>
                Input tokens:{' '}
                {run.inputTokens === null ? 'Unavailable' : run.inputTokens}
              </p>

              <p>
                Output tokens:{' '}
                {run.outputTokens === null ? 'Unavailable' : run.outputTokens}
              </p>

              <p>
                Total tokens:{' '}
                {run.totalTokens === null ? 'Unavailable' : run.totalTokens}
              </p>

              <p>
                End-to-end output rate:{' '}
                {run.endToEndOutputRate === null
                  ? 'Unavailable'
                  : `${run.endToEndOutputRate.toFixed(2)} tokens/sec`}
              </p>

              {run.mode === 'tool' && (
                <>
                  <p>Tool calls: {run.toolMeasurements.length}</p>

                  {run.toolMeasurements.map((tool, index) => (
                    <p key={`${run.id}-${index}`}>
                      {tool.name}: {tool.durationMs.toFixed(2)} ms
                    </p>
                  ))}
                </>
              )}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}
