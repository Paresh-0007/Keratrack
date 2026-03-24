import "./globals.css";
import LayoutClient from "./LayoutClient";

export const metadata = {
  title: "KeraTrack",
  description: "AI-powered Hair Loss Stage Prediction Platform",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>
        <LayoutClient>{children}</LayoutClient>
      </body>
    </html>
  );
}
