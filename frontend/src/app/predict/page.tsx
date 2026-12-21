"use client";

import React, { useState } from 'react';
import DisclaimerBanner from '@/components/DisclaimerBanner';
import { AlertCircle, CheckCircle2, Clock, Cpu, FileUp, Loader2, Sparkles } from 'lucide-react';

interface PredictionData {
  predicted_class: string;
  class_index: number;
  confidence: number;
  probabilities: Record<string, number>;
  inference_time_ms: number;
  architecture_used: string;
  original_image_size: string;
  disclaimer: string;
}

const CLASS_COLORS: Record<string, { bg: string; text: string; bar: string }> = {
  Normal: { bg: "bg-emerald-50", text: "text-emerald-700", bar: "bg-emerald-500" },
  Cyst: { bg: "bg-blue-50", text: "text-blue-700", bar: "bg-blue-500" },
  Tumor: { bg: "bg-rose-50", text: "text-rose-700", bar: "bg-rose-500" },
  Stone: { bg: "bg-amber-50", text: "text-amber-700", bar: "bg-amber-500" },
};

export default function PredictPage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [architecture, setArchitecture] = useState<string>("vgg16");
  const [loading, setLoading] = useState<boolean>(false);
  const [result, setResult] = useState<PredictionData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setError("Please select a kidney CT image to analyze.");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("architecture", architecture);

    try {
      const response = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errJson = await response.json();
        throw new Error(errJson.detail || `Server returned error ${response.status}`);
      }

      const data: PredictionData = await response.json();
      setResult(data);
    } catch (err: any) {
      setError(err.message || "Failed to reach inference server. Is FastAPI running on port 8000?");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <DisclaimerBanner />

      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-900 tracking-tight">
          Kidney CT Image Inference
        </h1>
        <p className="text-sm text-slate-500">
          Upload an axial CT slice and evaluate diagnostic predictions across any of the four architectures.
        </p>
      </div>

      <div className="grid md:grid-cols-12 gap-8">
        {/* Upload & Model Selection Form */}
        <div className="md:col-span-5 bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
          <form onSubmit={handlePredict}>
            {/* Architecture Selector */}
            <div className="mb-5">
              <label className="block text-xs font-semibold text-slate-700 uppercase mb-2">
                Select Model Architecture
              </label>
              <select
                value={architecture}
                onChange={(e) => setArchitecture(e.target.value)}
                className="w-full px-3 py-2 text-sm border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-sky-500 bg-white"
              >
                <option value="vgg16">VGG16 (Caffe Zero-Centering)</option>
                <option value="resnet50">ResNet50 (Residual Caffe Mode)</option>
                <option value="densenet121">DenseNet121 (Dense Torch Mode)</option>
                <option value="efficientnetb0">EfficientNetB0 (Internal Rescaling)</option>
              </select>
            </div>

            {/* Dropzone File Uploader */}
            <div className="mb-5">
              <label className="block text-xs font-semibold text-slate-700 uppercase mb-2">
                Upload Kidney CT Scan (PNG/JPEG)
              </label>
              <div className="border-2 border-dashed border-slate-300 rounded-xl p-6 text-center hover:border-sky-500 transition-colors bg-slate-50">
                <input
                  type="file"
                  accept="image/png, image/jpeg, image/jpg"
                  onChange={handleFileChange}
                  className="hidden"
                  id="ct-upload-input"
                />
                <label
                  htmlFor="ct-upload-input"
                  className="cursor-pointer flex flex-col items-center justify-center"
                >
                  <FileUp className="w-8 h-8 text-sky-600 mb-2" />
                  <span className="text-sm font-semibold text-slate-700">
                    Click to select CT slice
                  </span>
                  <span className="text-xs text-slate-400 mt-1">
                    Accepts 2D axial kidney CT slices
                  </span>
                </label>
              </div>
            </div>

            {/* Preview Box */}
            {previewUrl && (
              <div className="mb-5">
                <span className="block text-xs font-semibold text-slate-600 mb-1">Image Preview:</span>
                <div className="relative rounded-lg overflow-hidden border border-slate-200 bg-black flex items-center justify-center max-h-56">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={previewUrl}
                    alt="CT Preview"
                    className="object-contain max-h-56 w-auto"
                  />
                </div>
              </div>
            )}

            {/* Submit Button */}
            <button
              type="submit"
              disabled={loading || !selectedFile}
              className={`w-full py-2.5 px-4 rounded-lg text-sm font-semibold text-white shadow-md transition-all flex items-center justify-center ${
                loading || !selectedFile
                  ? "bg-slate-300 cursor-not-allowed"
                  : "bg-sky-600 hover:bg-sky-500"
              }`}
            >
              {loading ? (
                <>
                  <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                  Analyzing Slice...
                </>
              ) : (
                <>
                  <Sparkles className="w-4 h-4 mr-2" />
                  Run Inference
                </>
              )}
            </button>
          </form>

          {error && (
            <div className="mt-4 p-3 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-700 flex items-start">
              <AlertCircle className="w-4 h-4 mr-2 text-rose-500 mt-0.5 flex-shrink-0" />
              <div>{error}</div>
            </div>
          )}
        </div>

        {/* Results Area */}
        <div className="md:col-span-7">
          {result ? (
            <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
              <div className="flex items-center justify-between border-b border-slate-100 pb-4 mb-5">
                <div>
                  <span className="text-xs font-bold text-slate-400 uppercase tracking-wider">
                    Model Classification Output
                  </span>
                  <h3 className="text-xl font-bold text-slate-900 mt-0.5">
                    Diagnosis: <span className={CLASS_COLORS[result.predicted_class]?.text || "text-slate-900"}>{result.predicted_class}</span>
                  </h3>
                </div>
                <div className="text-right">
                  <span className="text-xs text-slate-400 block">Confidence</span>
                  <span className="text-2xl font-extrabold text-slate-900">
                    {(result.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              </div>

              {/* Class Probabilities Bar Chart */}
              <div className="mb-6">
                <h4 className="text-xs font-semibold text-slate-700 uppercase mb-3">
                  Softmax Probability Distribution
                </h4>
                <div className="space-y-3">
                  {Object.entries(result.probabilities).map(([className, prob]) => {
                    const pct = (prob * 100).toFixed(1);
                    const isWinner = className === result.predicted_class;
                    return (
                      <div key={className}>
                        <div className="flex justify-between text-xs mb-1">
                          <span className={`font-medium ${isWinner ? "font-bold text-slate-900" : "text-slate-600"}`}>
                            {className} {isWinner && "✓"}
                          </span>
                          <span className="text-slate-500 font-mono">{pct}%</span>
                        </div>
                        <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${
                              CLASS_COLORS[className]?.bar || "bg-sky-500"
                            }`}
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Metadata details */}
              <div className="grid grid-cols-3 gap-3 border-t border-slate-100 pt-4 text-xs text-slate-600">
                <div className="flex items-center">
                  <Clock className="w-4 h-4 mr-1.5 text-slate-400" />
                  <div>
                    <span className="block font-semibold text-slate-700">Latency</span>
                    {result.inference_time_ms} ms
                  </div>
                </div>
                <div className="flex items-center">
                  <Cpu className="w-4 h-4 mr-1.5 text-slate-400" />
                  <div>
                    <span className="block font-semibold text-slate-700">Model</span>
                    {result.architecture_used.toUpperCase()}
                  </div>
                </div>
                <div className="flex items-center">
                  <CheckCircle2 className="w-4 h-4 mr-1.5 text-slate-400" />
                  <div>
                    <span className="block font-semibold text-slate-700">Original Size</span>
                    {result.original_image_size}
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="bg-slate-50 border-2 border-dashed border-slate-200 rounded-xl p-12 text-center h-full flex flex-col items-center justify-center">
              <Cpu className="w-12 h-12 text-slate-300 mb-3" />
              <h3 className="text-base font-semibold text-slate-600">Awaiting CT Input</h3>
              <p className="text-xs text-slate-400 max-w-sm mt-1">
                Select an architecture, upload a kidney CT slice, and click &quot;Run Inference&quot; to calculate class probabilities.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
