"use client";

import React, { useEffect, useState } from 'react';
import DisclaimerBanner from '@/components/DisclaimerBanner';
import { Award, BarChart2, Check, Clock, Cpu, Info, ShieldAlert } from 'lucide-react';

interface MetricItem {
  architecture: string;
  accuracy: number;
  macro_f1: number;
  macro_precision: number;
  macro_recall: number;
  roc_auc_macro?: number;
  latency_ms?: number;
  is_champion?: boolean;
}

export default function ComparisonPage() {
  const [metrics, setMetrics] = useState<MetricItem[]>([]);
  const [champion, setChampion] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [source, setSource] = useState<string>("");

  useEffect(() => {
    async function fetchComparison() {
      try {
        const res = await fetch("http://127.0.0.1:8000/comparison");
        if (res.ok) {
          const data = await res.json();
          if (data.status === "success") {
            setMetrics(data.metrics || []);
            setChampion(data.champion_architecture || null);
            setSource(data.source || "");
          }
        }
      } catch {
        // API offline
      } finally {
        setLoading(false);
      }
    }
    fetchComparison();
  }, []);

  return (
    <div>
      <DisclaimerBanner />

      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-900 tracking-tight">
          Model Comparison & Benchmark Evaluation
        </h1>
        <p className="text-sm text-slate-500">
          Comparing the four CNN architectures on the exact same untouched test split (1,790 slices).
        </p>
      </div>

      {champion && (
        <div className="bg-gradient-to-r from-amber-500 to-orange-500 text-white rounded-xl p-5 mb-8 flex items-center justify-between shadow-md">
          <div className="flex items-center space-x-4">
            <div className="p-3 bg-white/20 rounded-lg">
              <Award className="w-8 h-8 text-white" />
            </div>
            <div>
              <span className="text-xs font-bold uppercase tracking-wider text-amber-100">
                Official Benchmark Champion
              </span>
              <h2 className="text-2xl font-extrabold">{champion.toUpperCase()}</h2>
              <p className="text-xs text-amber-100 mt-0.5">
                Selected based on highest Validation Macro F1-Score under strict zero-leakage protocol.
              </p>
            </div>
          </div>
        </div>
      )}

      {loading ? (
        <div className="bg-white p-12 text-center rounded-xl border border-slate-200">
          <BarChart2 className="w-8 h-8 text-sky-500 animate-pulse mx-auto mb-2" />
          <span className="text-sm font-semibold text-slate-600">Loading benchmark evaluation metrics...</span>
        </div>
      ) : metrics.length > 0 ? (
        <div className="space-y-8">
          {/* Detailed Table */}
          <div className="bg-white rounded-xl border border-slate-200 overflow-hidden shadow-sm">
            <div className="p-4 border-b border-slate-100 bg-slate-50 flex justify-between items-center">
              <h3 className="font-bold text-sm text-slate-800">Test Partition Benchmark Summary</h3>
              <span className="text-xs text-slate-400 font-mono">Source: {source}</span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-100 text-slate-700 font-semibold uppercase tracking-wider">
                  <tr>
                    <th className="py-3 px-4">Architecture</th>
                    <th className="py-3 px-4">Accuracy</th>
                    <th className="py-3 px-4">Macro F1</th>
                    <th className="py-3 px-4">Macro Precision</th>
                    <th className="py-3 px-4">Macro Recall</th>
                    <th className="py-3 px-4">ROC-AUC (OvR)</th>
                    <th className="py-3 px-4">Latency</th>
                    <th className="py-3 px-4">Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {metrics.map((row) => (
                    <tr
                      key={row.architecture}
                      className={row.is_champion ? "bg-amber-50/50 font-semibold" : "hover:bg-slate-50"}
                    >
                      <td className="py-3 px-4 font-bold text-slate-900">
                        {row.architecture.toUpperCase()}
                        {row.is_champion && (
                          <span className="ml-2 px-1.5 py-0.5 text-[10px] rounded bg-amber-100 text-amber-800">
                            Champion
                          </span>
                        )}
                      </td>
                      <td className="py-3 px-4 font-mono">{(row.accuracy * 100).toFixed(2)}%</td>
                      <td className="py-3 px-4 font-mono text-sky-700">{(row.macro_f1 * 100).toFixed(2)}%</td>
                      <td className="py-3 px-4 font-mono">{(row.macro_precision * 100).toFixed(2)}%</td>
                      <td className="py-3 px-4 font-mono">{(row.macro_recall * 100).toFixed(2)}%</td>
                      <td className="py-3 px-4 font-mono">
                        {row.roc_auc_macro ? (row.roc_auc_macro * 100).toFixed(2) + "%" : "N/A"}
                      </td>
                      <td className="py-3 px-4 font-mono text-slate-500">
                        {row.latency_ms ? `${row.latency_ms.toFixed(1)} ms` : "N/A"}
                      </td>
                      <td className="py-3 px-4">
                        <span className="inline-flex items-center text-emerald-600 font-medium">
                          <Check className="w-3.5 h-3.5 mr-1" /> Evaluated
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Visual Comparison Cards */}
          <div className="grid md:grid-cols-2 lg:grid-cols-4 gap-4">
            {metrics.map((m) => (
              <div
                key={m.architecture}
                className={`bg-white p-5 rounded-xl border ${
                  m.is_champion ? "border-amber-400 ring-2 ring-amber-200" : "border-slate-200"
                }`}
              >
                <div className="flex justify-between items-center mb-2">
                  <h4 className="font-bold text-slate-900">{m.architecture.toUpperCase()}</h4>
                  {m.is_champion && <Award className="w-4 h-4 text-amber-500" />}
                </div>
                <div className="text-3xl font-extrabold text-slate-900 mb-1">
                  {(m.macro_f1 * 100).toFixed(1)}%
                </div>
                <div className="text-xs text-slate-500 mb-4">Macro F1 Score</div>

                <div className="space-y-1.5 text-xs border-t border-slate-100 pt-3 text-slate-600">
                  <div className="flex justify-between">
                    <span>Accuracy:</span>
                    <span className="font-mono font-semibold">{(m.accuracy * 100).toFixed(2)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Precision:</span>
                    <span className="font-mono font-semibold">{(m.macro_precision * 100).toFixed(2)}%</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Recall:</span>
                    <span className="font-mono font-semibold">{(m.macro_recall * 100).toFixed(2)}%</span>
                  </div>
                  {m.latency_ms && (
                    <div className="flex justify-between">
                      <span>Latency:</span>
                      <span className="font-mono font-semibold">{m.latency_ms.toFixed(1)} ms</span>
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="bg-white rounded-xl border border-slate-200 p-8 text-center max-w-xl mx-auto shadow-sm">
          <Info className="w-10 h-10 text-sky-600 mx-auto mb-3" />
          <h3 className="text-base font-bold text-slate-800">Benchmark Data Pending</h3>
          <p className="text-xs text-slate-500 mt-2 mb-4">
            To view live benchmark metrics and champion ranking, train the four models in Google Colab 
            using <code className="bg-slate-100 px-1 py-0.5 rounded text-slate-800">notebooks/02_model_training.ipynb</code>, 
            then run <code className="bg-slate-100 px-1 py-0.5 rounded text-slate-800">python -m src.evaluation.compare_models</code>.
          </p>
          <div className="text-left bg-slate-50 p-4 rounded-lg text-xs font-mono text-slate-700">
            # Command to run evaluation across all 4 models:<br />
            python -m src.evaluation.compare_models
          </div>
        </div>
      )}
    </div>
  );
}
