"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "framer-motion";
import { Activity, LineChart, Brain } from "lucide-react";

export default function LayoutClient({
  children,
}: {
  children: React.ReactNode;
}) {
  const pathname = usePathname();

  const navItems = [
    { name: "Home", href: "/", icon: <Activity size={16} /> },
    { name: "Predict", href: "/predict", icon: <Brain size={16} /> },
    { name: "History", href: "/history", icon: <LineChart size={16} /> },
    { name: "Diet", href: "/diet", icon: <Activity size={16} /> },
  ];

  return (
    <div className="bg-slate-950 text-white min-h-screen flex flex-col">
      {/* NAVBAR */}
      <nav className="sticky top-0 z-50 backdrop-blur-xl bg-white/5 border-b border-white/10">
        <div className="max-w-7xl mx-auto px-6 py-4 flex items-center justify-between">
          <Link
            href="/"
            className="flex items-center gap-2 font-semibold text-lg"
          >
            <div className="w-8 h-8 rounded-xl bg-blue-600 flex items-center justify-center">
              <Activity size={16} />
            </div>
            KeraTrack
          </Link>

          <div className="hidden md:flex items-center gap-6 text-sm">
            {navItems.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className="relative flex items-center gap-2 text-gray-300 hover:text-white"
              >
                {item.icon}
                {item.name}

                {pathname === item.href && (
                  <motion.div
                    layoutId="navbar-indicator"
                    className="absolute -bottom-2 left-0 right-0 h-[2px] bg-blue-500 rounded-full"
                  />
                )}
              </Link>
            ))}
          </div>

          <div className="flex items-center gap-3">
            <Link
              href="/login"
              className="text-sm text-gray-300 hover:text-white"
            >
              Login
            </Link>
            <Link
              href="/signup"
              className="px-4 py-2 rounded-4xl bg-blue-600 hover:bg-blue-700 text-sm"
            >
              Get Started
            </Link>
          </div>
        </div>
      </nav>

      {/* MAIN */}
      <main className="flex-1">{children}</main>

      {/* FOOTER */}
      <footer className="border-t border-white/10 bg-white/5 backdrop-blur-xl text-center text-gray-500 py-6 text-sm">
        © {new Date().getFullYear()} KeraTrack. All rights reserved.
      </footer>
    </div>
  );
}
