import React, { useEffect, useRef, useState } from "react";
import { fetchMedia, readMjpeg } from "../api.js";

export default function AuthenticatedImage({ src, stream = false, onError, alt, ...props }) {
  const [url, setUrl] = useState("");
  const [error, setError] = useState("");
  const errorHandler = useRef(onError);
  errorHandler.current = onError;

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    let objectUrl = "";
    setUrl("");
    setError("");

    const display = (blob) => {
      if (!active) return;
      const next = URL.createObjectURL(blob);
      setUrl(next);
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = next;
    };
    const load = async () => {
      if (!src) return;
      if (src.startsWith("blob:") || src.startsWith("data:")) {
        setUrl(src);
        return;
      }
      const response = await fetchMedia(src, controller.signal);
      if (stream) {
        await readMjpeg(response, display);
        if (active) throw new Error("Live stream ended.");
      } else {
        display(await response.blob());
      }
    };
    load().catch((failure) => {
      if (!active || failure.name === "AbortError") return;
      setError(failure.message);
      errorHandler.current?.(failure);
    });
    return () => {
      active = false;
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [src, stream]);

  if (error) return <span role="alert">Media unavailable: {error}</span>;
  if (!url) return <span>Loading media...</span>;
  return <img {...props} src={url} alt={alt} onError={onError} />;
}
