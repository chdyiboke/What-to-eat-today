/** @type {import('next').NextConfig} */
// 后端服务地址（构建时注入到 rewrites，供服务端代理使用）
// Docker 环境通过 build args 传入 http://backend:8000；本地开发默认 http://localhost:8000
const backendUrl = process.env.BACKEND_URL || 'http://localhost:8000'

const nextConfig = {
  images: {
    domains: ['localhost', 'via.placeholder.com'],
  },
  
  // Docker 环境配置
  output: 'standalone',

  // 将前端相对请求 /api/* 代理到后端服务，
  // 避免浏览器端因 NEXT_PUBLIC_API_URL 未注入而把请求打到前端自身导致 404
  async rewrites() {
    return [
      {
        source: '/api/:path*',
        destination: `${backendUrl}/api/:path*`,
      },
    ]
  },
}

module.exports = nextConfig