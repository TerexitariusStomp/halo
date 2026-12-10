const INDEX_URL = "https://pnolyrxbuyrqclkpscsw.supabase.co/storage/v1/object/public/site/index.html";

Deno.serve(async () => {
  const response = await fetch(INDEX_URL, { cache: "no-store" });
  if (!response.ok) {
    return new Response("The site files are not available.", { status: 502 });
  }
  const html = await response.text();
  return new Response(html, {
    headers: {
      "content-type": "text/html; charset=utf-8",
      "cache-control": "public, max-age=60",
    },
  });
});
