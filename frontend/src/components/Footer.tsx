import React from 'react';

export default function Footer() {
  return (
    <footer className="bg-white border-t border-slate-200 mt-16 py-8">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center text-xs text-slate-500">
        <p className="font-semibold text-slate-700 mb-1">
          Kidney CT Multi-Model Disease Classification Platform
        </p>
        <p className="mb-2">
          Deep Convolutional Networks: VGG16, ResNet50, DenseNet121, and EfficientNetB0.
        </p>
      </div>
    </footer>
  );
}
