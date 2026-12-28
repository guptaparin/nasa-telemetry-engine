import type { NextConfig } from "next";

// Every view is a client page that reads the local API, so there is nothing to cache or prerender.
const nextConfig: NextConfig = {};

export default nextConfig;
