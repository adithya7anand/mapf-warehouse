// Render every page of a PDF to PNG with PDFKit, to look at what will print.
// Usage: swift poster/print/render_pages.swift <file.pdf> <output-dir> [pixels-per-point]
import AppKit
import Foundation
import PDFKit

let args = CommandLine.arguments
guard args.count >= 3, let doc = PDFDocument(url: URL(fileURLWithPath: args[1])) else {
    print("usage: render_pages.swift <file.pdf> <output-dir> [pixels-per-point]")
    exit(1)
}
let outDir = URL(fileURLWithPath: args[2])
let scale = args.count > 3 ? (Double(args[3]) ?? 1.5) : 1.5
try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
print("pages: \(doc.pageCount)")
for i in 0..<doc.pageCount {
    guard let page = doc.page(at: i) else { continue }
    let box = page.bounds(for: .mediaBox)
    let mm = { (pt: CGFloat) in String(format: "%.1f", pt / 72 * 25.4) }
    print("page \(i + 1): \(mm(box.width)) x \(mm(box.height)) mm")
    let w = Int(box.width * scale), h = Int(box.height * scale)
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                              space: CGColorSpaceCreateDeviceRGB(),
                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { continue }
    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.scaleBy(x: scale, y: scale)
    page.draw(with: .mediaBox, to: ctx)
    guard let img = ctx.makeImage(),
          let png = NSBitmapImageRep(cgImage: img).representation(using: .png, properties: [:]) else { continue }
    try png.write(to: outDir.appendingPathComponent(String(format: "page-%02d.png", i + 1)))
}
