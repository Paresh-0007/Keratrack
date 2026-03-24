"use client";

import { useState, useEffect } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { Loader2 } from "lucide-react";

interface LifestyleEntry {
  id?: number;
  date: string;
  stress_level: number;
  sleep_hours: number;
  exercise_minutes: number;
  water_intake: number;
  notes: string;
}

export default function LifestyleTracker() {
  const [entry, setEntry] = useState<LifestyleEntry>({
    date: new Date().toISOString().split("T")[0],
    stress_level: 5,
    sleep_hours: 7,
    exercise_minutes: 30,
    water_intake: 2,
    notes: "",
  });

  const [history, setHistory] = useState<LifestyleEntry[]>([]);
  const [loading, setLoading] = useState(false);
  const router = useRouter();

  useEffect(() => {
    fetchHistory();
  }, []);

  const fetchHistory = async () => {
    const token = localStorage.getItem("token");
    if (!token) return router.push("/login");

    try {
      const res = await fetch(
        "http://127.0.0.1:8000/diet/lifestyle/history?days=30",
        {
          headers: { Authorization: `Bearer ${token}` },
        },
      );

      const data = await res.json();
      setHistory(Array.isArray(data) ? data : []);
    } catch (e) {
      console.error(e);
    }
  };

  const submitEntry = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);

    try {
      const token = localStorage.getItem("token");

      await fetch("http://127.0.0.1:8000/diet/lifestyle", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify(entry),
      });

      await fetchHistory();

      setEntry({
        date: new Date().toISOString().split("T")[0],
        stress_level: 5,
        sleep_hours: 7,
        exercise_minutes: 30,
        water_intake: 2,
        notes: "",
      });
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  /* ================= HELPERS ================= */

  const avg = (fn: (e: LifestyleEntry) => number) =>
    history.length > 0
      ? fn(
          history.reduce((a, b) => ({ ...a, val: fn(a) + fn(b) }) as any),
        ).toFixed(1)
      : "0";

  const avgStress =
    history.reduce((sum, e) => sum + e.stress_level, 0) / (history.length || 1);

  const avgSleep =
    history.reduce((sum, e) => sum + e.sleep_hours, 0) / (history.length || 1);

  const avgExercise =
    history.reduce((sum, e) => sum + e.exercise_minutes, 0) /
    (history.length || 1);

  const avgWater =
    history.reduce((sum, e) => sum + e.water_intake, 0) / (history.length || 1);

  /* ================= UI ================= */

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-blue-950 to-slate-900 text-white px-6 py-16">
      <div className="max-w-6xl mx-auto space-y-10">
        {/* HEADER */}
        <div>
          <h1 className="text-3xl font-bold">Lifestyle Intelligence</h1>
          <p className="text-gray-400">
            Track daily habits affecting your hair health
          </p>
        </div>

        <div className="grid lg:grid-cols-2 gap-8">
          {/* FORM */}
          <motion.div
            initial={{ opacity: 0, x: -30 }}
            animate={{ opacity: 1, x: 0 }}
            className="p-6 rounded-3xl bg-white/5 border border-white/10 backdrop-blur-xl"
          >
            <h2 className="text-xl font-semibold mb-6">Log Entry</h2>

            <form onSubmit={submitEntry} className="space-y-5">
              <input
                type="date"
                value={entry.date}
                onChange={(e) => setEntry({ ...entry, date: e.target.value })}
                className="input"
              />

              <div>
                <label className="text-sm text-gray-400">
                  Stress: {entry.stress_level}/10
                </label>
                <input
                  type="range"
                  min="1"
                  max="10"
                  value={entry.stress_level}
                  onChange={(e) =>
                    setEntry({
                      ...entry,
                      stress_level: +e.target.value,
                    })
                  }
                  className="w-full"
                />
              </div>

              <input
                type="number"
                placeholder="Sleep Hours"
                value={entry.sleep_hours}
                onChange={(e) =>
                  setEntry({
                    ...entry,
                    sleep_hours: +e.target.value,
                  })
                }
                className="input"
              />

              <input
                type="number"
                placeholder="Exercise Minutes"
                value={entry.exercise_minutes}
                onChange={(e) =>
                  setEntry({
                    ...entry,
                    exercise_minutes: +e.target.value,
                  })
                }
                className="input"
              />

              <input
                type="number"
                step="0.1"
                placeholder="Water Intake (L)"
                value={entry.water_intake}
                onChange={(e) =>
                  setEntry({
                    ...entry,
                    water_intake: +e.target.value,
                  })
                }
                className="input"
              />

              <textarea
                placeholder="Notes"
                value={entry.notes}
                onChange={(e) => setEntry({ ...entry, notes: e.target.value })}
                className="input"
              />

              <button className="w-full py-3 rounded-4xl bg-blue-600 hover:bg-blue-700">
                {loading ? "Saving..." : "Save Entry"}
              </button>
            </form>
          </motion.div>

          {/* HISTORY */}
          <motion.div
            initial={{ opacity: 0, x: 30 }}
            animate={{ opacity: 1, x: 0 }}
            className="p-6 rounded-3xl bg-white/5 border border-white/10 backdrop-blur-xl"
          >
            <h2 className="text-xl font-semibold mb-6">Recent Entries</h2>

            {history.length === 0 ? (
              <p className="text-gray-500">No entries yet</p>
            ) : (
              <div className="space-y-4 max-h-[400px] overflow-y-auto">
                {history.slice(0, 10).map((h) => (
                  <motion.div
                    key={h.id}
                    whileHover={{ scale: 1.02 }}
                    className="p-4 rounded-xl bg-white/5 border border-white/10"
                  >
                    <div className="text-sm text-gray-400 mb-2">
                      {new Date(h.date).toLocaleDateString()}
                    </div>

                    <div className="grid grid-cols-2 gap-2 text-sm">
                      <p>Stress: {h.stress_level}</p>
                      <p>Sleep: {h.sleep_hours}h</p>
                      <p>Exercise: {h.exercise_minutes}m</p>
                      <p>Water: {h.water_intake}L</p>
                    </div>

                    {h.notes && (
                      <p className="text-gray-400 text-sm mt-2 italic">
                        "{h.notes}"
                      </p>
                    )}
                  </motion.div>
                ))}
              </div>
            )}
          </motion.div>
        </div>

        {/* STATS */}
        {history.length > 0 && (
          <div className="grid md:grid-cols-4 gap-6">
            <Stat label="Stress" value={avgStress.toFixed(1)} />
            <Stat label="Sleep" value={`${avgSleep.toFixed(1)}h`} />
            <Stat label="Exercise" value={`${Math.round(avgExercise)}m`} />
            <Stat label="Water" value={`${avgWater.toFixed(1)}L`} />
          </div>
        )}

        {/* NAV */}
        <div className="flex gap-4">
          <button
            onClick={() => router.push("/diet")}
            className="px-6 py-3 rounded-4xl bg-blue-600"
          >
            Diet Plan
          </button>

          <button
            onClick={() => router.push("/")}
            className="px-6 py-3 rounded-4xl bg-gray-600"
          >
            Home
          </button>
        </div>
      </div>
    </div>
  );
}

/* STAT CARD */
function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="p-6 rounded-3xl bg-white/5 border border-white/10 text-center">
      <div className="text-2xl font-bold text-blue-400">{value}</div>
      <div className="text-sm text-gray-400">{label}</div>
    </div>
  );
}
