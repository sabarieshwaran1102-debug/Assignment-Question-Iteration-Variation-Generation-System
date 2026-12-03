import { useState, useEffect, useCallback, useRef } from 'react'

export interface ApiState<T> {
  data: T | null
  loading: boolean
  error: string | null
  reload: () => void
}

/** Auto-fetches `fn()` on mount and whenever `deps` change. */
export function useApi<T>(fn: () => Promise<T>, deps: unknown[] = []): ApiState<T> {
  const [data, setData]       = useState<T | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError]     = useState<string | null>(null)
  const counter               = useRef(0)

  const run = useCallback(async () => {
    const id = ++counter.current
    setLoading(true)
    setError(null)
    try {
      const result = await fn()
      if (id === counter.current) setData(result)
    } catch (e: unknown) {
      if (id === counter.current) setError(e instanceof Error ? e.message : String(e))
    } finally {
      if (id === counter.current) setLoading(false)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)

  useEffect(() => { run() }, [run])

  return { data, loading, error, reload: run }
}
