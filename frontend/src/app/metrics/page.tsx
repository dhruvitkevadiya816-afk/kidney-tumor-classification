import React from 'react';
import DisclaimerBanner from '@/components/DisclaimerBanner';
import { Activity, BarChart, CheckCircle2, Layers, PieChart, ShieldAlert } from 'lucide-react';

export default function MetricsPage() {
  return (
    <div>
      <DisclaimerBanner />

      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-900 tracking-tight">
          Clinical Evaluation Metrics & Confusion Matrices
        </h1>
        <p className="text-sm text-slate-500">
          Academic reference detailing multi-class evaluation mathematics, confusion matrix analysis, and class imbalance mitigation.
        </p>
      </div>

      <div className="grid md:grid-cols-2 gap-6 mb-8">
        {/* Metric Formulations */}
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-base font-bold text-slate-900 flex items-center mb-3">
            <BarChart className="w-4 h-4 mr-2 text-sky-600" />
            Mathematical Formulations
          </h3>
          <div className="space-y-4 text-xs text-slate-600">
            <div className="p-3 bg-slate-50 rounded-lg">
              <span className="font-bold text-slate-900 block mb-1">1. Macro-Averaged F1 Score (Primary Selection Metric)</span>
              <p className="mb-1 text-slate-500">
                Calculates the unweighted arithmetic mean of F1 scores across all 4 classes, giving equal weight to minority classes (e.g., Stone: 1,360) and majority classes (Normal: 5,002):
              </p>
              <code className="text-sky-700 font-mono font-semibold">
                Macro-F1 = (F1_Normal + F1_Cyst + F1_Tumor + F1_Stone) / 4
              </code>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg">
              <span className="font-bold text-slate-900 block mb-1">2. Per-Class Specificity (True Negative Rate)</span>
              <p className="mb-1 text-slate-500">
                Crucial in medical imaging to evaluate how reliably the model avoids false-positive tumor or stone alarms:
              </p>
              <code className="text-sky-700 font-mono font-semibold">
                Specificity = True Negatives / (True Negatives + False Positives)
              </code>
            </div>

            <div className="p-3 bg-slate-50 rounded-lg">
              <span className="font-bold text-slate-900 block mb-1">3. One-vs-Rest (OvR) ROC-AUC</span>
              <p className="mb-1 text-slate-500">
                Measures the degree of class separability across all possible classification thresholds for each disease category.
              </p>
            </div>
          </div>
        </div>

        {/* Diagnostic Classes Guide */}
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-base font-bold text-slate-900 flex items-center mb-3">
            <Layers className="w-4 h-4 mr-2 text-indigo-600" />
            Class Distribution & Diagnostic Targets
          </h3>
          <div className="space-y-3">
            <div className="flex items-center justify-between p-3 border border-slate-100 rounded-lg">
              <div>
                <span className="font-bold text-xs text-slate-900">Normal (Class 0)</span>
                <span className="text-[11px] text-slate-500 block">Healthy renal parenchyma without focal lesions.</span>
              </div>
              <span className="px-2.5 py-1 rounded bg-slate-100 text-xs font-mono font-semibold text-slate-700">
                5,002 slices
              </span>
            </div>

            <div className="flex items-center justify-between p-3 border border-slate-100 rounded-lg">
              <div>
                <span className="font-bold text-xs text-slate-900">Cyst (Class 1)</span>
                <span className="text-[11px] text-slate-500 block">Fluid-filled renal lesions with thin, smooth margins.</span>
              </div>
              <span className="px-2.5 py-1 rounded bg-slate-100 text-xs font-mono font-semibold text-slate-700">
                3,284 slices
              </span>
            </div>

            <div className="flex items-center justify-between p-3 border border-slate-100 rounded-lg">
              <div>
                <span className="font-bold text-xs text-slate-900">Tumor (Class 2)</span>
                <span className="text-[11px] text-slate-500 block">Renal cell carcinoma / solid lesions with contrast enhancement.</span>
              </div>
              <span className="px-2.5 py-1 rounded bg-slate-100 text-xs font-mono font-semibold text-slate-700">
                2,283 slices
              </span>
            </div>

            <div className="flex items-center justify-between p-3 border border-slate-100 rounded-lg">
              <div>
                <span className="font-bold text-xs text-slate-900">Stone (Class 3)</span>
                <span className="text-[11px] text-slate-500 block">Hyperdense nephrolithiasis / calculi in the collecting system.</span>
              </div>
              <span className="px-2.5 py-1 rounded bg-slate-100 text-xs font-mono font-semibold text-slate-700">
                1,360 slices
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Confusion Matrix Analysis */}
      <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
        <h3 className="text-base font-bold text-slate-900 mb-3 flex items-center">
          <Activity className="w-4 h-4 mr-2 text-emerald-600" />
          Confusion Matrix Inspection
        </h3>
        <p className="text-xs text-slate-600 mb-4 leading-relaxed">
          The evaluation scripts automatically generate 300 DPI publication heatmaps with both raw counts 
          and row-normalized recall percentages. All artifacts are saved to <code className="bg-slate-100 px-1 py-0.5 rounded text-slate-800">results/figures/</code>.
        </p>

        <div className="bg-slate-50 p-4 rounded-lg border border-slate-200 text-xs text-slate-700 font-mono">
          # Example output files generated during evaluation:<br />
          results/figures/vgg16_test_confusion_matrix.png<br />
          results/figures/resnet50_test_confusion_matrix.png<br />
          results/figures/densenet121_test_confusion_matrix.png<br />
          results/figures/efficientnetb0_test_confusion_matrix.png<br />
          results/figures/model_comparison_bar.png
        </div>
      </div>
    </div>
  );
}
