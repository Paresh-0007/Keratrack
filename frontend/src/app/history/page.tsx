"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Chart as ChartJS,
  LineElement,
  LinearScale,
  CategoryScale,
  PointElement,
  Tooltip,
  Legend,
} from "chart.js";
import { Line } from "react-chartjs-2";
import { motion } from "framer-motion";
import Link from "next/link";
import Image from "next/image";

ChartJS.register(
  LineElement,
  LinearScale,
  CategoryScale,
  PointElement,
  Tooltip,
  Legend,
);

const STAGE_MAP = {
  LEVEL_1: { value: 1, name: "Level 1", color: "#22c55e" },
  LEVEL_2: { value: 2, name: "Level 2", color: "#4ade80" },
  LEVEL_3: { value: 3, name: "Level 3", color: "#facc15" },
  LEVEL_4: { value: 4, name: "Level 4", color: "#fb923c" },
  LEVEL_5: { value: 5, name: "Level 5", color: "#f472b6" },
  LEVEL_6: { value: 6, name: "Level 6", color: "#a78bfa" },
  LEVEL_7: { value: 7, name: "Level 7", color: "#ef4444" },
};

const FILTERS = [
  { label: "7 Days", value: "week" },
  { label: "30 Days", value: "month" },
  { label: "All Time", value: "all" },
];

interface HistoryItem {
  id: string;
  created_at: string;
  predicted_stage: keyof typeof STAGE_MAP;
  confidence: number;
  image_path: string;
}

export default function HistoryPage() {
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [filtered, setFiltered] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [filter, setFilter] = useState("all");
  const [modalImg, setModalImg] = useState<string | null>(null);
  const router = useRouter();

  useEffect(() => {
    const fetchHistory = async () => {
      const token = localStorage.getItem("token");
      if (!token) {
        router.push("/login");
        return;
      }

      const res = await fetch("http://127.0.0.1:8000/history", {
        headers: { Authorization: `Bearer ${token}` },
      });

      const data = await res.json();
      const list = Array.isArray(data) ? data : data.data || data.history || [];

      setHistory(list);
      setFiltered(list);
      setLoading(false);
    };

    fetchHistory();
  }, []);

  useEffect(() => {
    if (filter === "all") return setFiltered(history);

    const now = new Date();
    let cutoff = new Date();

    if (filter === "week") cutoff.setDate(now.getDate() - 7);
    if (filter === "month") cutoff.setDate(now.getDate() - 30);

    setFiltered(history.filter((h) => new Date(h.created_at) > cutoff));
  }, [filter, history]);

  const avgStage =
    filtered.reduce((acc, h) => acc + STAGE_MAP[h.predicted_stage].value, 0) /
    (filtered.length || 1);

  const chartData = {
    labels: filtered.map((h) => new Date(h.created_at).toLocaleDateString()),
    datasets: [
      {
        label: "Stage",
        data: filtered.map((h) => STAGE_MAP[h.predicted_stage].value),
        borderColor: "#3b82f6",
        tension: 0.4,
        pointRadius: 6,
      },
    ],
  };

  const chartOptions = {
    responsive: true,
    plugins: { legend: { display: false } },
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-950 via-blue-950 to-slate-900 text-white px-6 py-16">
      <div className="max-w-6xl mx-auto space-y-10">
        {/* HEADER */}
        <div className="flex flex-col lg:flex-row justify-between gap-4">
          <div>
            <h1 className="text-3xl font-bold">Hair Health Analytics</h1>
            <p className="text-gray-400 text-sm">
              Track your progression over time
            </p>
          </div>

          <div className="flex gap-2 flex-wrap">
            {FILTERS.map((f) => (
              <button
                key={f.value}
                onClick={() => setFilter(f.value)}
                className={`px-4 py-2 rounded-4xl ${
                  filter === f.value
                    ? "bg-blue-600"
                    : "bg-white/5 border border-white/10"
                }`}
              >
                {f.label}
              </button>
            ))}

            <Link href="/predict">
              <button className="px-4 py-2 rounded-4xl bg-blue-600">
                + Scan
              </button>
            </Link>
          </div>
        </div>

        {/* INSIGHT */}
        <div className="p-6 rounded-3xl bg-white/5 border border-white/10">
          <p className="text-gray-400 text-sm">Average Stage</p>
          <h2 className="text-3xl font-bold text-blue-400">
            {avgStage.toFixed(2)}
          </h2>
        </div>

        {/* CHART */}
        <div className="p-6 rounded-3xl bg-white/5 border border-white/10">
          <Line data={chartData} options={chartOptions} />
        </div>

        {/* TIMELINE */}
        <div className="grid md:grid-cols-2 gap-6">
          {filtered.map((item) => (
            <motion.div
              key={item.id}
              whileHover={{ scale: 1.02 }}
              className="p-4 rounded-3xl bg-white/5 border border-white/10"
            >
              <div className="flex gap-4 items-center">
                <Image
                  src={`http://127.0.0.1:8000/${item.image_path}`}
                  alt="scan"
                  width={80}
                  height={80}
                  className="rounded-xl cursor-pointer"
                  onClick={() =>
                    setModalImg(`http://127.0.0.1:8000/${item.image_path}`)
                  }
                />

                <div>
                  <h3 className="font-semibold text-blue-400">
                    {STAGE_MAP[item.predicted_stage].name}
                  </h3>
                  <p className="text-gray-400 text-sm">
                    {(item.confidence * 100).toFixed(2)}%
                  </p>
                  <p className="text-xs text-gray-500">
                    {new Date(item.created_at).toLocaleString()}
                  </p>
                </div>
              </div>
            </motion.div>
          ))}
        </div>

        {/* EMPTY */}
        {!loading && filtered.length === 0 && (
          <p className="text-gray-400 text-center">No data yet</p>
        )}

        {/* MODAL */}
        {modalImg && (
          <div
            onClick={() => setModalImg(null)}
            className="fixed inset-0 bg-black/70 flex items-center justify-center"
          >
            <Image
              src={modalImg}
              alt="full"
              width={500}
              height={500}
              className="rounded-xl"
            />
          </div>
        )}
      </div>
    </div>
  );
}
