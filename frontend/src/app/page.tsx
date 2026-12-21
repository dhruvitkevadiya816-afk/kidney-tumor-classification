"use client";

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import DisclaimerBanner from '@/components/DisclaimerBanner';
import { ArrowRight, BarChart3, CheckCircle, Database, Layers, ShieldCheck, Stethoscope, Zap } from 'lucide-react';

interface ModelInfo {
  name: string;
  id: string;
  type: string;
  params: string;
  depth: string;
  preprocessing: string;
  description: string;
}

const MODELS: ModelInfo[] = [
  {
    name: "VGG16",
    id: "vgg16",
    type: "Plain Deep CNN",
    params: "14.7 Million",
    depth: "16 Layers (5 Blocks)",
    preprocessing: "BGR Zero-Centering (Caffe)",
    description: "Classic architecture utilizing uniform 3x3 convolutions. Lacks residual connections or batch normalization.",
  },
  {
    name: "ResNet50",
    id: "resnet50",
    type: "Residual Network",
    params: "23.6 Million",
    depth: "50 Layers (Bottleneck)",
    preprocessing: "BGR Zero-Centering (Caffe)",
    description: "Introduced identity shortcut connections to solve vanishing gradients in deep networks.",
  },
  {
    name: "DenseNet121",
    id: "densenet121",
    type: "Densely Connected CNN",
    params: "7.0 Million",
    depth: "121 Layers (4 Blocks)",
    preprocessing: "Standardization (Torch)",
    description: "Every layer receives concatenated feature maps from all prior layers, maximizing feature reuse.",
  },
  {
    name: "EfficientNetB0",
    id: "efficientnetb0",
    type: "Compound Scaled MBConv",
    params: "4.0 Million",
    depth: "MBConv + SE Blocks",
    preprocessing: "Internal Rescaling (Pass-through)",
    description: "Optimized via compound coefficient scaling for maximum accuracy per parameter.",
  },
];

export default function Dashboard() {
  const [modelStatus, setModelStatus] = useState<Record<string, boolean>>({});
  const [champion, setChampion] = useState<string | null>(null);

  useEffect(() => {
    async function fetchModels() {
      try {
        const res = await fetch("http://127.0.0.1:8000/models");
        if (res.ok) {
          const data = await res.json();
          const statusMap: Record<string, boolean> = {};
          for (const [key, val] of Object.entries(data.models as Record<string, any>)) {
            statusMap[key] = val.available;
          }
          setModelStatus(statusMap);
          if (data.champion_model) {
            setChampion(data.champion_model);
          }
        }
      } catch {
        // API offline
      }
    }
    fetchModels();
  }, []);

  return (
    <div>
      <DisclaimerBanner />

      {/* Hero Section */}
      <div className="bg-gradient-to-r from-sky-900 to-indigo-900 rounded-2xl p-8 mb-8 text-white shadow-xl">
        <div className="max-w-3xl">
          <span className="inline-flex items-center px-3 py-1 rounded-full text-xs font-semibold bg-sky-500/20 text-sky-200 border border-sky-400/30 mb-4">
            B.Tech Final-Year Capstone Project
          </span>
          <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight mb-3">
            Multi-Model Kidney CT Disease Classification
          </h1>
          <p className="text-slate-200 text-sm sm:text-base leading-relaxed mb-6">
            A controlled, reproducible comparative study evaluating <strong>VGG16</strong>, <strong>ResNet50</strong>, 
            <strong>DenseNet121</strong>, and <strong>EfficientNetB0</strong> on 11,929 unique kidney CT slices. 
            All models share an identical train/val/test split and architecture-tailored preprocessing.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link
              href="/predict"
              className="inline-flex items-center px-5 py-2.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-white font-medium text-sm transition-all shadow-md"
            >
              <Stethoscope className="w-4 h-4 mr-2" />
              Test CT Predictor
            </Link>
            <Link
              href="/comparison"
              className="inline-flex items-center px-5 py-2.5 rounded-lg bg-white/10 hover:bg-white/20 text-white font-medium text-sm transition-all border border-white/20"
            >
              <BarChart3 className="w-4 h-4 mr-2" />
              View Benchmark Results
            </Link>
          </div>
        </div>
      </div>

      {/* Key Dataset & Protocol Statistics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center text-slate-500 text-xs font-semibold uppercase mb-1">
            <Database className="w-4 h-4 mr-1.5 text-sky-600" />
            Verified Dataset
          </div>
          <div className="text-2xl font-bold text-slate-900">11,929</div>
          <div className="text-xs text-slate-500 mt-1">Exact unique slices (0 duplicates)</div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center text-slate-500 text-xs font-semibold uppercase mb-1">
            <Layers className="w-4 h-4 mr-1.5 text-indigo-600" />
            Diagnostic Classes
          </div>
          <div className="text-2xl font-bold text-slate-900">4 Categories</div>
          <div className="text-xs text-slate-500 mt-1">Normal, Cyst, Tumor, Stone</div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center text-slate-500 text-xs font-semibold uppercase mb-1">
            <ShieldCheck className="w-4 h-4 mr-1.5 text-emerald-600" />
            Split Integrity
          </div>
          <div className="text-2xl font-bold text-slate-900">8349 / 1790 / 1790</div>
          <div className="text-xs text-slate-500 mt-1">Train (70%) / Val (15%) / Test (15%)</div>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
          <div className="flex items-center text-slate-500 text-xs font-semibold uppercase mb-1">
            <Zap className="w-4 h-4 mr-1.5 text-amber-600" />
            Selection Metric
          </div>
          <div className="text-2xl font-bold text-slate-900">Macro F1</div>
          <div className="text-xs text-slate-500 mt-1">
            {champion ? `Champion: ${champion.toUpperCase()}` : "Selected on Validation Set"}
          </div>
        </div>
      </div>

      {/* Architectures Under Evaluation */}
      <div className="mb-8">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-xl font-bold text-slate-900">Pretrained CNN Architectures</h2>
          <Link href="/comparison" className="text-sm font-medium text-sky-600 hover:text-sky-700 flex items-center">
            Detailed Comparison <ArrowRight className="w-4 h-4 ml-1" />
          </Link>
        </div>

        <div className="grid md:grid-cols-2 gap-5">
          {MODELS.map((model) => {
            const isReady = modelStatus[model.id] ?? false;
            const isChamp = champion === model.id;
            return (
              <div
                key={model.id}
                className={`bg-white rounded-xl border p-6 transition-all hover:shadow-md relative ${
                  isChamp ? "border-sky-500 ring-2 ring-sky-200" : "border-slate-200"
                }`}
              >
                {isChamp && (
                  <span className="absolute top-4 right-4 px-2 py-0.5 rounded text-[11px] font-bold bg-amber-100 text-amber-800 border border-amber-300">
                    ★ Champion Model
                  </span>
                )}
                <div className="flex items-center justify-between mb-2">
                  <h3 className="text-lg font-bold text-slate-900">{model.name}</h3>
                  <span className="text-xs font-semibold px-2 py-0.5 rounded bg-slate-100 text-slate-700">
                    {model.type}
                  </span>
                </div>
                <p className="text-xs text-slate-600 mb-4">{model.description}</p>
                <div className="grid grid-cols-2 gap-2 text-xs border-t border-slate-100 pt-3 text-slate-500">
                  <div>
                    <span className="font-semibold text-slate-700">Parameters:</span> {model.params}
                  </div>
                  <div>
                    <span className="font-semibold text-slate-700">Depth:</span> {model.depth}
                  </div>
                  <div className="col-span-2">
                    <span className="font-semibold text-slate-700">Preprocessing:</span> {model.preprocessing}
                  </div>
                </div>
                <div className="mt-4 pt-3 border-t border-slate-100 flex items-center justify-between">
                  <span className="text-xs flex items-center">
                    {isReady ? (
                      <span className="text-emerald-600 flex items-center font-medium">
                        <CheckCircle className="w-3.5 h-3.5 mr-1" /> Checkpoint Loaded
                      </span>
                    ) : (
                      <span className="text-slate-400">Checkpoint in Colab / Pending</span>
                    )}
                  </span>
                  <Link
                    href={`/predict?model=${model.id}`}
                    className="text-xs font-semibold text-sky-600 hover:text-sky-700"
                  >
                    Inference &rarr;
                  </Link>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
