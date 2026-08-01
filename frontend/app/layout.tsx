import type { Metadata } from "next";
import { headers } from "next/headers";
import "./globals.css";

export async function generateMetadata(): Promise<Metadata> {
  const requestHeaders = await headers();
  const host = requestHeaders.get("host") ?? "ragforge.local";
  const protocol = requestHeaders.get("x-forwarded-proto") ?? "https";
  const origin = `${protocol}://${host}`;
  return {
    title: "RAGForge｜保险智能问答工作台",
    description: "可上传文档与音视频、保留页码和时间戳引用的保险 RAG 知识库工作台。",
    icons: { icon: "/favicon.svg", shortcut: "/favicon.svg" },
    openGraph: {
      title: "RAGForge｜保险智能问答工作台",
      description: "上传资料、混合检索、证据引用与真实评测，在一个工作台完成。",
      images: [{ url: `${origin}/og-console.png`, width: 1774, height: 887, alt: "RAGForge insurance RAG workspace" }],
    },
  };
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN">
      <body>{children}</body>
    </html>
  );
}
