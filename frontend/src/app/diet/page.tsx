"use client";

import { useState, useEffect } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { Loader2 } from "lucide-react";

interface NutrientInfo {
  daily_target: number;
  unit: string;
  sources: string[];
  importance: string;
}

interface DietRecommendation {
  id: number;
  recommended_nutrients: Record<string, NutrientInfo>;
  meal_plan?: any;
  supplements?: any[];
  confidence_score: number;
  reasoning: string;
  created_at: string;
}

interface DietAssessment {
  age: number;
  gender: string;
  weight: number;
  height: number;
  activity_level: string;
}

export default function DietDashboard() {
  const [recommendations, setRecommendations] =
    useState<DietRecommendation | null>(null);
  const [loading, setLoading] = useState(true);
  const [showAssessmentForm, setShowAssessmentForm] = useState(false);

  const [assessment, setAssessment] = useState<DietAssessment>({
    age: 25,
    gender: "male",
    weight: 70,
    height: 170,
    activity_level: "moderate",
  });

  const router = useRouter();

  /* ================= FETCH ================= */
  useEffect(() => {
    fetchRecommendations();
  }, []);

  const fetchRecommendations = async () => {
    const token = localStorage.getItem("token");
    if (!token) return router.push("/login");

    try {
      const res = await fetch("http://127.0.0.1:8000/diet/recommendations", {
        headers: { Authorization: `Bearer ${token}` },
      });

      if (res.status === 400) {
        setShowAssessmentForm(true);
      } else if (res.ok) {
        const data = await res.json();
        setRecommendations(data);
      }
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const submitAssessment = async (e: any) => {
    e.preventDefault();

    const token = localStorage.getItem("token");

    try {
      await fetch("http://127.0.0.1:8000/diet/assessment", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify(assessment),
      });

      setShowAssessmentForm(false);
      fetchRecommendations();
    } catch (e) {
      console.error(e);
    }
  };

  /* ================= LOADING ================= */
  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-950 text-white">
        <div className="flex flex-col items-center gap-3">
          <Loader2 className="animate-spin text-blue-400" />
          <p className="text-gray-400">Generating AI diet plan...</p>
        </div>
      </div>
    );
  }

  /* ================= ASSESSMENT ================= */
  if (showAssessmentForm) {
    return (
      <div className="min-h-screen bg-gradient-to-br from-slate-950 via-blue-950 to-slate-900 text-white flex justify-center py-16 px-6">
        <motion.div
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          className="w-full max-w-xl p-8 rounded-3xl bg-white/5 border border-white/10 backdrop-blur-xl shadow-2xl"
        >
          <h2 className="text-2xl font-bold mb-6">Diet Assessment</h2>

          <form onSubmit={submitAssessment} className="space-y-4">
            <input
              type="number"
              placeholder="Age"
              value={assessment.age}
              onChange={(e) =>
                setAssessment({ ...assessment, age: +e.target.value })
              }
              className="input"
              required
            />

            <input
              type="number"
              placeholder="Weight (kg)"
              value={assessment.weight}
              onChange={(e) =>
                setAssessment({ ...assessment, weight: +e.target.value })
              }
              className="input"
              required
            />

            <input
              type="number"
              placeholder="Height (cm)"
              value={assessment.height}
              onChange={(e) =>
                setAssessment({ ...assessment, height: +e.target.value })
              }
              className="input"
              required
            />

            <select
              value={assessment.activity_level}
              onChange={(e) =>
                setAssessment({ ...assessment, activity_level: e.target.value })
              }
              className="input"
            >
              <option value="sedentary">Sedentary</option>
              <option value="moderate">Moderate</option>
              <option value="active">Active</option>
            </select>

            <button className="w-full py-3 rounded-4xl bg-blue-600 hover:bg-blue-700 transition">
              Generate Plan
            </button>
          </form>
        </motion.div>
      </div>
    );
  }

  /* ================= SAFETY ================= */
  if (!recommendations) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-950 text-white">
        <p className="text-red-400">Unable to load diet plan</p>
      </div>
    );
  }

  /* ================= DASHBOARD ================= */
  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-blue-950 to-slate-900 text-white px-6 py-16">
      <div className="max-w-6xl mx-auto space-y-10">
        {/* HEADER */}
        <div>
          <h1 className="text-3xl font-bold">Nutrition Intelligence</h1>
          <p className="text-gray-400">
            AI-powered diet optimization for hair health
          </p>
        </div>

        {/* AI INSIGHT */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          className="p-6 rounded-3xl bg-white/5 border border-white/10"
        >
          <h3 className="text-lg font-semibold mb-2">AI Insight</h3>
          <p className="text-gray-300">{recommendations.reasoning}</p>
        </motion.div>

        {/* NUTRIENTS */}
        <div className="grid md:grid-cols-2 gap-6">
          {Object.entries(recommendations.recommended_nutrients || {}).map(
            ([key, val]) => (
              <div
                key={key}
                className="p-5 rounded-3xl bg-white/5 border border-white/10"
              >
                <h4 className="font-semibold capitalize">
                  {key.replace("_", " ")}
                </h4>
                <p className="text-blue-400 font-bold">
                  {val.daily_target} {val.unit}
                </p>
                <p className="text-sm text-gray-400 mt-2">{val.importance}</p>
              </div>
            ),
          )}
        </div>

        {/* SUPPLEMENTS */}
        {(recommendations.supplements ?? []).length > 0 && (
          <div className="p-6 rounded-3xl bg-white/5 border border-white/10">
            <h3 className="font-semibold mb-4">Supplements</h3>
            <div className="grid md:grid-cols-2 gap-4">
              {(recommendations.supplements ?? []).map((s, i) => (
                <div key={i} className="p-4 border border-white/10 rounded-xl">
                  <p className="font-medium">{s.name}</p>
                  <p className="text-sm text-gray-400">{s.reason}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* ACTIONS */}
        <div className="flex gap-4 flex-wrap">
          <button
            onClick={() => setShowAssessmentForm(true)}
            className="px-6 py-3 rounded-4xl bg-gray-600 hover:bg-gray-700"
          >
            Update Assessment
          </button>

          <button
            onClick={() => router.push("/diet/lifestyle")}
            className="px-6 py-3 rounded-4xl bg-green-600 hover:bg-green-700"
          >
            Track Lifestyle
          </button>
        </div>
      </div>
    </div>
  );
}
