import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TransformerBench AI",
  description: "Reproducible research on robust, calibrated, resource-aware transformer selection.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
