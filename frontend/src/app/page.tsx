"use client";

import { motion } from "framer-motion";
import Link from "next/link";
import Image from "next/image";
import {
  UploadCloud,
  Brain,
  LineChart,
  Salad,
  Activity,
  TrendingUp,
} from "lucide-react";

export default function Landing() {
  return (
    <div className="bg-gradient-to-br from-slate-950 via-blue-950 to-slate-900 text-white">
      {/* HERO */}
      <section className="min-h-screen flex items-center justify-center px-6">
        <div className="max-w-7xl w-full grid md:grid-cols-2 gap-12 items-center">
          <motion.div
            initial={{ opacity: 0, y: 40 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7 }}
          >
            <h1 className="text-5xl md:text-6xl font-extrabold leading-tight mb-6">
              Precision Hair Loss
              <span className="text-blue-400 block">Stage Detection</span>
            </h1>

            <p className="text-gray-300 text-lg mb-8 max-w-lg">
              KeraTrack leverages AI to analyze scalp images, classify hair loss
              stages, and guide you with actionable insights for long-term hair
              health.
            </p>

            <div className="flex gap-4">
              <a
                href="#upload"
                className="px-6 py-3 bg-blue-600 rounded-4xl shadow-lg hover:scale-105 hover:bg-blue-700 transition"
              >
                Get Started
              </a>

              <Link
                href="/history"
                className="px-6 py-3 border border-white/20 rounded-4xl hover:bg-white/10 transition"
              >
                View Analytics
              </Link>
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.9 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.7 }}
            className="flex justify-center"
          >
            <div className="w-80 h-80 rounded-3xl bg-gradient-to-br from-blue-500/20 to-purple-500/20 backdrop-blur-xl shadow-2xl flex items-center justify-center">
              <motion.div
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ duration: 0.7 }}
                className="flex justify-center"
              >
                <div className="w-80 h-80 rounded-3xl bg-gradient-to-br from-blue-500/10 to-purple-500/10 backdrop-blur-xl shadow-2xl flex items-center justify-center">
                  <HairPredictionAnimation />
                </div>
              </motion.div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* HOW IT WORKS */}
      <section className="py-24 px-6">
        <h2 className="text-3xl font-bold text-center mb-16">How It Works</h2>

        <div className="grid md:grid-cols-3 gap-10 max-w-6xl mx-auto">
          <Step
            icon={<UploadCloud />}
            title="Upload Image"
            desc="Securely upload your scalp image for analysis."
          />
          <Step
            icon={<Brain />}
            title="AI Processing"
            desc="Our model evaluates hair loss patterns precisely."
          />
          <Step
            icon={<LineChart />}
            title="Get Insights"
            desc="Receive stage classification and recommendations."
          />
        </div>
      </section>

      {/* FEATURES */}
      <section className="py-24 px-6 bg-white/5 backdrop-blur">
        <h2 className="text-3xl font-bold text-center mb-16">
          Platform Capabilities
        </h2>

        <div className="grid md:grid-cols-3 gap-8 max-w-6xl mx-auto">
          <Feature
            icon={<Salad />}
            title="Diet Intelligence"
            desc="Personalized nutrition aligned with hair health."
          />
          <Feature
            icon={<Activity />}
            title="Lifestyle Tracking"
            desc="Monitor sleep, stress and activity patterns."
          />
          <Feature
            icon={<TrendingUp />}
            title="Progress Analytics"
            desc="Track improvements with data-driven insights."
          />
        </div>
      </section>

      {/* BENEFITS */}
      <section className="py-24 px-6">
        <div className="max-w-5xl mx-auto text-center">
          <h2 className="text-3xl font-bold mb-6">
            Built for Long-Term Hair Health
          </h2>

          <p className="text-gray-400 mb-10">
            KeraTrack is designed to move beyond detection — enabling continuous
            monitoring, behavioral insights, and personalized intervention
            strategies.
          </p>

          <div className="flex justify-center gap-6 flex-wrap">
            <Badge text="Privacy Focused" />
            <Badge text="AI Driven" />
            <Badge text="Real-Time Insights" />
            <Badge text="Clinical Approach" />
          </div>
        </div>
      </section>
    </div>
  );
}

/* Step Component */
function Step({ icon, title, desc }: any) {
  return (
    <motion.div
      whileHover={{ scale: 1.05 }}
      className="p-6 rounded-3xl bg-white/5 backdrop-blur border border-white/10 shadow-xl text-center"
    >
      <div className="mb-4 flex justify-center text-blue-400">{icon}</div>
      <h3 className="text-lg font-semibold mb-2">{title}</h3>
      <p className="text-gray-400 text-sm">{desc}</p>
    </motion.div>
  );
}

/* Feature Component */
function Feature({ icon, title, desc }: any) {
  return (
    <motion.div
      whileHover={{ y: -5 }}
      className="p-6 rounded-3xl bg-white/5 backdrop-blur border border-white/10 shadow-xl"
    >
      <div className="mb-4 text-blue-400">{icon}</div>
      <h3 className="text-lg font-semibold mb-2">{title}</h3>
      <p className="text-gray-400 text-sm">{desc}</p>
    </motion.div>
  );
}

/* Badge */
function Badge({ text }: { text: string }) {
  return (
    <div className="px-4 py-2 rounded-4xl border border-white/20 text-sm text-gray-300">
      {text}
    </div>
  );
}

function HairPredictionAnimation() {
  return (
    <div className="relative w-80 h-80 flex items-center justify-center">
      {/* Glow Background */}
      <motion.div
        animate={{ scale: [1, 1.1, 1] }}
        transition={{ duration: 3, repeat: Infinity }}
        className="absolute w-72 h-72 rounded-3xl bg-blue-500/10 blur-2xl"
      />

      {/* Main Image */}
      {/* CENTER BASE (glass card) */}
      <div className="relative w-72 h-72 rounded-3xl bg-gradient-to-br from-blue-500/10 to-purple-500/10 backdrop-blur-xl border border-white/10 shadow-2xl" />

      {/* TOP-LEFT IMAGE (coming out) */}
      <motion.div
        initial={{ opacity: 0, x: -40, y: -40, scale: 0.9 }}
        animate={{ opacity: 1, x: -20, y: -20, scale: 1 }}
        transition={{ duration: 0.8 }}
        className="absolute z-20 top-[-100px] left-[-100px]"
      >
        <motion.div
          animate={{ y: [0, -8, 0] }}
          transition={{ duration: 4, repeat: Infinity }}
          className="rounded-2xl overflow-hidden shadow-[0_20px_60px_rgba(0,0,0,0.6)] border border-white/10"
        >
          <div className="relative">
            <Image
              src="/hairloss.png"
              alt="Hair Loss Input"
              width={300}
              height={300}
              className="object-cover filter hue-rotate-[200deg] saturate-150 brightness-90"
            />
            <div className="absolute inset-0 bg-blue-500/10 mix-blend-overlay" />
          </div>
        </motion.div>
      </motion.div>

      {/* BOTTOM-RIGHT IMAGE (coming out) */}
      <motion.div
        initial={{ opacity: 0, x: 40, y: 40, scale: 0.9 }}
        animate={{ opacity: 1, x: 20, y: 20, scale: 1 }}
        transition={{ duration: 0.8, delay: 0.2 }}
        className="absolute z-20 bottom-[-70px] right-[-200px]"
      >
        <motion.div
          animate={{ y: [0, 8, 0] }}
          transition={{ duration: 4, repeat: Infinity, delay: 0.5 }}
          className="rounded-2xl overflow-hidden shadow-[0_20px_60px_rgba(0,0,0,0.6)] border border-white/10"
        >
          <div className="relative">
            <Image
              src="/hairlossstages.png"
              alt="Hair Loss Stages"
              width={400}
              height={300}
              className="object-cover filter hue-rotate-[200deg] saturate-150 brightness-90"
            />
            <div className="absolute inset-0 bg-blue-500/10 mix-blend-overlay" />
          </div>
        </motion.div>
      </motion.div>

      {/* SUBTLE GLOW */}
      <div className="absolute w-80 h-80 bg-blue-500/10 blur-3xl rounded-full" />

      {/* Scanning Overlay */}
      <motion.div
        initial={{ y: -120, opacity: 0 }}
        animate={{ y: 120, opacity: [0, 1, 0] }}
        transition={{ duration: 2, repeat: Infinity }}
        className="absolute w-56 h-10 bg-gradient-to-b from-transparent via-blue-400/30 to-transparent blur-md"
      />

      {/* Stage Label */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: [0.5, 1, 0.5] }}
        transition={{ duration: 2, repeat: Infinity }}
        className="absolute top-[100px] left-[30px] text-blue-100 text-2xl font-semibold tracking-[0.2em]"
      >
        Predict HairLoss Stage Before its too late....
      </motion.div>
    </div>
  );
}
