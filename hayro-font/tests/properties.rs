use hayro_font::hayro_syntax::Pdf;
use hayro_font::hayro_syntax::object::Dict;
use hayro_font::hayro_syntax::object::dict::keys::{FONT, RESOURCES};
use hayro_font::kurbo::Rect;
use hayro_font::{
    CMapResolverFn, FontCache, FontProperties, FontQuery, FontResolverFn, StandardFont,
};
use hayro_test_support::PdfBuilder;
use std::sync::Arc;

fn properties(font: &str, objects: &[(u32, &str)]) -> String {
    let builder = objects.iter().fold(
        PdfBuilder::with_content("", "/Font << /F 5 0 R >>").object(5, font),
        |builder, (number, body)| builder.object(*number, *body),
    );
    let pdf = Pdf::new(builder.build()).unwrap();
    let dict = pdf.pages()[0]
        .raw()
        .get::<Dict<'_>>(RESOURCES)
        .and_then(|resources| resources.get::<Dict<'_>>(FONT))
        .and_then(|fonts| fonts.get::<Dict<'_>>(b"F"))
        .unwrap();
    let cmap_resolver: CMapResolverFn = Arc::new(|_| None);
    let font = FontCache::new()
        .font(&dict, &font_resolver(), &cmap_resolver)
        .unwrap();

    describe(font.properties().unwrap())
}

fn font_resolver() -> FontResolverFn {
    Arc::new(|query| match query {
        FontQuery::Standard(font) => Some(font.font_data()),
        FontQuery::Fallback(query) => Some(query.pick_standard_font().font_data()),
    })
}

fn describe(properties: &FontProperties<'_>) -> String {
    format!(
        "{:?} descriptor={} flags={:?} weight={:?} italic_angle={:?} ascent={:?} descent={:?} \
         cap_height={:?} stem_v={:?} bbox={:?}",
        properties.base_font().map(|name| name.as_str().to_string()),
        properties.descriptor().is_some(),
        properties.flags().map(|flags| flags.bits()),
        properties.weight(),
        properties.italic_angle(),
        properties.ascent(),
        properties.descent(),
        properties.cap_height(),
        properties.stem_v(),
        properties
            .bbox()
            .map(|Rect { x0, y0, x1, y1 }| [x0, y0, x1, y1]),
    )
}

#[test]
fn simple_font_with_descriptor() {
    assert_eq!(
        properties(
            "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Helvetica-Bold /FontDescriptor 6 0 R >>",
            &[(
                6,
                "<< /Type /FontDescriptor /FontName /ABCDEF+Helvetica-Bold /Flags 2097216 \
                 /FontWeight 650.5 /ItalicAngle -12.5 /Ascent 718 /Descent -207 /CapHeight 718 \
                 /StemV 140 /FontBBox [1003 962 -170 -228] >>",
            )],
        ),
        "Some(\"ABCDEF+Helvetica-Bold\") descriptor=true flags=Some(2097216) weight=Some(650.5) \
         italic_angle=Some(-12.5) ascent=Some(718.0) descent=Some(-207.0) cap_height=Some(718.0) \
         stem_v=Some(140.0) bbox=Some([-170.0, -228.0, 1003.0, 962.0])"
    );
}

#[test]
fn composite_font_with_descriptor_in_descendant() {
    assert_eq!(
        properties(
            "<< /Type /Font /Subtype /Type0 /BaseFont /Composite /Encoding /Identity-H \
             /DescendantFonts [6 0 R] >>",
            &[
                (
                    6,
                    "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Composite /CIDSystemInfo \
                     << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> \
                     /FontDescriptor 7 0 R >>",
                ),
                (
                    7,
                    "<< /Type /FontDescriptor /FontName /Composite /Flags 4 /ItalicAngle 0 \
                     /Ascent 880 /Descent -120 /CapHeight 700 /StemV 80 \
                     /FontBBox [0 -120 1000 880] >>",
                ),
            ],
        ),
        "Some(\"Composite\") descriptor=true flags=Some(4) weight=None italic_angle=Some(0.0) \
         ascent=Some(880.0) descent=Some(-120.0) cap_height=Some(700.0) stem_v=Some(80.0) \
         bbox=Some([0.0, -120.0, 1000.0, 880.0])"
    );
}

#[test]
fn standard_font_without_descriptor() {
    assert_eq!(
        properties("<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>", &[]),
        "Some(\"Courier\") descriptor=false flags=None weight=None italic_angle=None ascent=None \
         descent=None cap_height=None stem_v=None bbox=None"
    );
}

#[test]
fn standard_font_without_dictionary() {
    let font = FontCache::new()
        .standard_font(StandardFont::Helvetica, &font_resolver())
        .unwrap();

    assert!(font.properties().is_none());
}
