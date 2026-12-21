"use client";

import React, { useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Activity, BarChart2, CheckCircle2, FileText, Layers, Stethoscope, XCircle } from 'lucide-react';

export default function Navbar() {
  const pathname = usePathname();
  const [apiOnline, setApiOnline] = useState<boolean | null>(null);

  useEffect(() => {
    const checkApi = async () => {
      try {
        const res = await fetch("http://127.0.0.1:8000/health", { cache: "no-store" });
        setApiOnline(res.ok);
      } catch {
        setApiOnline(false);
      }
    };
    checkApi();
    const interval = setInterval(checkApi, 10000);
    return () => clearInterval(interval);
  }, []);

  const navItems = [
    { name: "Dashboard", href: "/", icon: Activity },
    { name: "Live Predictor", href: "/predict", icon: Stethoscope },
    { name: "Model Comparison", href: "/comparison", icon: BarChart2 },
    { name: "Evaluation & Metrics", href: "/metrics", icon: Layers },
    { name: "Methodology", href: "/about", icon: FileText },
  ];

  return (
    <header className="bg-white border-b border-slate-200 sticky top-0 z-50">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex justify-between h-16 items-center">
          <div className="flex items-center space-x-3">
            <div className="h-9 w-9 bg-sky-600 rounded-lg flex items-center justify-center text-white font-bold shadow-md">
              K
            </div>
            <div>
              <Link href="/" className="text-lg font-bold text-slate-900 tracking-tight">
                Kidney<span className="text-sky-600">CT</span> Benchmark
              </Link>
              <span className="block text-[10px] text-slate-500 font-medium uppercase tracking-wider">
                Multi-Model Research Platform
              </span>
            </div>
          </div>

          <nav className="hidden md:flex space-x-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`flex items-center px-3 py-2 rounded-md text-sm font-medium transition-colors ${
                    isActive
                      ? "bg-sky-50 text-sky-700 font-semibold"
                      : "text-slate-600 hover:text-slate-900 hover:bg-slate-50"
                  }`}
                >
                  <Icon className="h-4 w-4 mr-1.5" />
                  {item.name}
                </Link>
              );
            })}
          </nav>

          <div className="flex items-center">
            {apiOnline === null ? (
              <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium bg-slate-100 text-slate-600">
                Checking API...
              </span>
            ) : apiOnline ? (
              <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium bg-emerald-50 text-emerald-700 border border-emerald-200">
                <CheckCircle2 className="h-3.5 w-3.5 mr-1 text-emerald-500" />
                Backend API Live
              </span>
            ) : (
              <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-medium bg-rose-50 text-rose-700 border border-rose-200" title="Start API via: uvicorn api.main:app --reload">
                <XCircle className="h-3.5 w-3.5 mr-1 text-rose-500" />
                API Offline (Port 8000)
              </span>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
