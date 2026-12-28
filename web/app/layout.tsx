import type { Metadata } from "next";
import type { ReactNode } from "react";

import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "@fontsource/ibm-plex-mono/600.css";
import "./globals.css";

import { TopBar } from "@/components/TopBar";
import { ConnectionProvider } from "@/lib/connection";

export const metadata: Metadata = {
  title: "Telemetry Engine",
  description: "Streaming anomaly and spoofing detection on SMAP and MSL telemetry",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <ConnectionProvider>
          <TopBar />
          <main>{children}</main>
        </ConnectionProvider>
      </body>
    </html>
  );
}
