import React from 'react';
import DisclaimerBanner from '@/components/DisclaimerBanner';
import { BookOpen, CheckCircle, Cpu, FileText, Info, ShieldAlert } from 'lucide-react';

export default function AboutPage() {
  return (
    <div>
      <DisclaimerBanner />

      <div className="mb-6">
        <h1 className="text-2xl font-bold text-slate-900 tracking-tight">
          Research Methodology & System Architecture
        </h1>
        <p className="text-sm text-slate-500">
          Academic documentation of the deep learning experimental protocol, preprocessing mathematics, and research constraints.
        </p>
      </div>

      <div className="space-y-6">
        {/* Methodological Limitation Disclosure */}
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-base font-bold text-slate-900 flex items-center mb-3">
            <ShieldAlert className="w-4 h-4 mr-2 text-amber-500" />
            Image-Level Splitting & Research Integrity Disclosure
          </h3>
          <div className="text-xs text-slate-600 leading-relaxed space-y-2">
            <p>
              The public CT Kidney Dataset provides de-identified axial slices without patient-level DICOM metadata 
              (such as PatientID, SeriesUID, or StudyDate). Consequently, data partitioning was conducted strictly at 
              the image slice level rather than the patient level.
            </p>
            <p>
              While cryptographic hash deduplication (<code className="bg-slate-100 px-1 py-0.5 rounded text-slate-800">image_hash</code>) 
              eliminated all identical duplicate scans, potential correlation between adjacent slices of the same anatomical volume 
              cannot be ruled out. To guarantee scientific validity, <strong>all four models benchmark on the exact same manifest records</strong>, 
              preventing any comparative bias.
            </p>
          </div>
        </div>

        {/* Preprocessing Nuances */}
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-base font-bold text-slate-900 flex items-center mb-3">
            <Cpu className="w-4 h-4 mr-2 text-sky-600" />
            Architecture-Specific Input Preprocessing
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border border-slate-100">
              <thead className="bg-slate-50 text-slate-700 font-semibold uppercase">
                <tr>
                  <th className="py-2.5 px-3">Architecture</th>
                  <th className="py-2.5 px-3">Color Mode</th>
                  <th className="py-2.5 px-3">Pixel Range</th>
                  <th className="py-2.5 px-3">Transformation Applied</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-600">
                <tr>
                  <td className="py-2.5 px-3 font-bold text-slate-900">VGG16</td>
                  <td className="py-2.5 px-3 font-mono">BGR</td>
                  <td className="py-2.5 px-3 font-mono">[-128, 128]</td>
                  <td className="py-2.5 px-3">Subtracts ImageNet channel means [103.939, 116.779, 123.68]</td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 font-bold text-slate-900">ResNet50</td>
                  <td className="py-2.5 px-3 font-mono">BGR</td>
                  <td className="py-2.5 px-3 font-mono">[-128, 128]</td>
                  <td className="py-2.5 px-3">Subtracts ImageNet channel means (Caffe mode)</td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 font-bold text-slate-900">DenseNet121</td>
                  <td className="py-2.5 px-3 font-mono">RGB</td>
                  <td className="py-2.5 px-3 font-mono">[-2.1, 2.6]</td>
                  <td className="py-2.5 px-3">Divides by 255, standardizes with mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225]</td>
                </tr>
                <tr>
                  <td className="py-2.5 px-3 font-bold text-slate-900">EfficientNetB0</td>
                  <td className="py-2.5 px-3 font-mono">RGB</td>
                  <td className="py-2.5 px-3 font-mono">[0, 255]</td>
                  <td className="py-2.5 px-3 font-semibold text-sky-700">Pass-through float32 (internal Rescaling layer inside Keras graph)</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Two-Stage Protocol */}
        <div className="bg-white p-6 rounded-xl border border-slate-200 shadow-sm">
          <h3 className="text-base font-bold text-slate-900 flex items-center mb-3">
            <BookOpen className="w-4 h-4 mr-2 text-indigo-600" />
            Two-Stage Transfer Learning Protocol
          </h3>
          <div className="grid md:grid-cols-2 gap-4 text-xs text-slate-600">
            <div className="p-4 bg-slate-50 rounded-lg">
              <h4 className="font-bold text-slate-900 mb-1">Stage 1: Head Initialization</h4>
              <ul className="space-y-1 list-disc list-inside text-slate-500">
                <li>Pretrained ImageNet backbone is 100% frozen.</li>
                <li>Only GlobalAveragePooling + Dropout + Dense(4) head is trained.</li>
                <li>Optimizer: Adam with lr = 1e-3.</li>
                <li>Prevents gradient shocks from damaging pretrained weights.</li>
              </ul>
            </div>

            <div className="p-4 bg-slate-50 rounded-lg">
              <h4 className="font-bold text-slate-900 mb-1">Stage 2: Backbone Fine-Tuning</h4>
              <ul className="space-y-1 list-disc list-inside text-slate-500">
                <li>Top convolutional / residual / dense blocks unfrozen.</li>
                <li>BatchNormalization layers strictly frozen for stability.</li>
                <li>Optimizer: Adam with reduced lr = 1e-4.</li>
                <li>Adapts high-level feature extractors to renal CT pathology.</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
