"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { useConnection } from "@/lib/connection";

const VIEWS = [
  { href: "/", label: "Flight Deck" },
  { href: "/lab", label: "Fault Lab" },
  { href: "/bench", label: "Bench" },
];

export function TopBar() {
  const path = usePathname();
  return (
    <header className="topbar">
      <span className="brand">Telemetry Engine</span>
      <nav aria-label="Views">
        {VIEWS.map((view) => (
          <Link key={view.href} href={view.href} aria-current={path === view.href ? "page" : undefined}>
            {view.label}
          </Link>
        ))}
      </nav>
      <ConnectionLamp />
    </header>
  );
}

function ConnectionLamp() {
  const { state } = useConnection();
  return (
    <span className={`lamp lamp-${state}`} aria-live="polite">
      {{ checking: "CHECKING", online: "API ONLINE", offline: "API OFFLINE", unready: "API NOT READY" }[state]}
    </span>
  );
}
