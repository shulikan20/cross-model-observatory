import "./globals.css";
import Link from "next/link";

export const metadata = { title: "Cross-Model Representation Lab" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <nav>
          <b>Representation Lab</b>
          <Link href="/">Overview</Link>
          <Link href="/hypotheses">Hypotheses</Link>
          <Link href="/runs">Runs</Link>
          <Link href="/jobs">Jobs</Link>
          <Link href="/atlas">Atlas</Link>
          <Link href="/findings">Findings</Link>
        </nav>
        <main>{children}</main>
      </body>
    </html>
  );
}
